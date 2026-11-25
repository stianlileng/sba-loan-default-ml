"""Phase 5a and 5b: metrics beyond AUC, and calibrated versions.

For every model in each regime: AUC, Brier, log loss, PR-AUC, calibration
intercept and slope, expected calibration error, and a 10-bin quantile
calibration curve.

RF and XGB use class_weight / scale_pos_weight, so they predict around 44
percent default against a true rate near 2.5 percent. Their Brier and log loss
are expected to be terrible. The question is whether they stay ahead after
calibration.

Calibration is fit on training data only, through 5-fold out-of-fold
predictions, then applied to the test predictions. Same scheme for every model
including the statsmodels Probit, so no model gets a different deal.

Writes ext/output/phase5_*.csv.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ext_common as ec
from importlib import import_module

flexmod = import_module("21_flex_benchmarks")
FlexDesign = flexmod.FlexDesign
fit_probit = flexmod.fit_probit

warnings.filterwarnings("ignore")

SEED = 42
EPS = 1e-6
REGIMES = ("high", "low")
MODELS = ["probit", "flex_probit", "l2_logit", "rf", "xgb"]
OUT = ec.OUT


def make_fitters(spline_df, rf_leaf, xgb_par, l2_C):
    """model name -> function(Xtr, ytr, Xte) -> test probabilities."""
    def f_probit(Xtr, ytr, Xte):
        return fit_probit(Xtr, ytr, Xte, "probit")[0]

    def f_flex(Xtr, ytr, Xte):
        fd = FlexDesign(spline_df).fit(Xtr)
        return fit_probit(fd.transform(Xtr), ytr, fd.transform(Xte), "probit")[0]

    def f_l2(Xtr, ytr, Xte):
        fd = FlexDesign(spline_df).fit(Xtr)
        A, Bm = fd.transform(Xtr), fd.transform(Xte)
        sc = StandardScaler().fit(A)
        m = LogisticRegression(penalty="l2", C=l2_C, solver="lbfgs", max_iter=5000,
                               class_weight=None).fit(sc.transform(A), ytr)
        return m.predict_proba(sc.transform(Bm))[:, 1]

    def f_rf(Xtr, ytr, Xte):
        m = RandomForestClassifier(n_estimators=200, min_samples_leaf=rf_leaf,
                                   max_features="sqrt", class_weight="balanced",
                                   n_jobs=-1, random_state=SEED).fit(Xtr, ytr)
        return m.predict_proba(Xte)[:, 1]

    def f_xgb(Xtr, ytr, Xte):
        spw = (ytr == 0).sum() / (ytr == 1).sum()
        m = XGBClassifier(**xgb_par, subsample=0.8, colsample_bytree=0.8,
                          scale_pos_weight=spw, eval_metric="auc",
                          n_jobs=-1, random_state=SEED).fit(Xtr, ytr)
        return m.predict_proba(Xte)[:, 1]

    return {"probit": f_probit, "flex_probit": f_flex, "l2_logit": f_l2,
            "rf": f_rf, "xgb": f_xgb}


def oof_predictions(fitter, Xtr, ytr, seed=SEED):
    """5-fold out-of-fold train predictions, for fitting the calibrator."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.full(len(ytr), np.nan)
    for a, b in cv.split(Xtr, ytr):
        oof[b] = fitter(Xtr.iloc[a], ytr.iloc[a], Xtr.iloc[b])
    assert not np.isnan(oof).any()
    return oof


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_calibrators(oof, ytr):
    platt = LogisticRegression(solver="lbfgs", max_iter=5000)
    platt.fit(logit(oof).reshape(-1, 1), ytr)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(oof, np.asarray(ytr, dtype=float))
    return platt, iso


def apply_cal(kind, cal, p):
    if kind == "platt":
        return cal.predict_proba(logit(p).reshape(-1, 1))[:, 1]
    return cal.predict(p)


def ece(y, p, bins=10):
    """Expected calibration error on quantile bins."""
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    q[0], q[-1] = -np.inf, np.inf
    idx = np.digitize(p, q[1:-1])
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.sum() == 0:
            continue
        tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)


def cal_slope_intercept(y, p):
    """Regress y on logit(p). Perfect calibration gives intercept 0, slope 1."""
    m = LogisticRegression(solver="lbfgs", max_iter=5000)
    m.fit(logit(p).reshape(-1, 1), y)
    return float(m.intercept_[0]), float(m.coef_[0][0])


def metrics(y, p):
    y = np.asarray(y)
    pc = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    inter, slope = cal_slope_intercept(y, pc)
    return {"auc": ec.auc_rank(y, p), "brier": brier_score_loss(y, pc),
            "log_loss": log_loss(y, pc), "pr_auc": average_precision_score(y, p),
            "mean_pred": float(pc.mean()), "actual_rate": float(y.mean()),
            "cal_intercept": inter, "cal_slope": slope, "ece": ece(y, pc)}


def main():
    logf = open(OUT / "phase5_run.log", "w")

    def log(s=""):
        print(s, flush=True)
        logf.write(str(s) + "\n")
        logf.flush()

    ec.write_env("phase5_env.json")
    log("--- rebuild and verify against frozen split ---")
    X, y, meta = ec.build_frame()
    X_train, X_test, y_train, y_test = ec.verify_against_frozen(X, y, meta)
    sets = ec.option_b_sets(X_train, y_train, X_test, y_test, meta)

    rf_leaf, xgb_par = ec.tuned_params()
    with open(OUT / "phase1_picks.json") as f:
        pk = json.load(f)
    spline_df = {k: int(v) for k, v in pk["spline_df"].items()}
    l2_C = {k: float(v) for k, v in pk["l2_C"].items()}

    rows, curves = [], []
    for r in REGIMES:
        Xtr, ytr, Xte, yte = sets[r]
        fits = make_fitters(spline_df[r], rf_leaf[r], xgb_par[r], l2_C[r])
        log(f"\n{'=' * 70}\nregime {r}: train {len(ytr):,}/{int(ytr.sum()):,} def | "
            f"test {len(yte):,}/{int(yte.sum()):,} def (rate {yte.mean():.4%})")
        for m in MODELS:
            p_te = fits[m](Xtr, ytr, Xte)
            oof = oof_predictions(fits[m], Xtr, ytr)
            platt, iso = fit_calibrators(oof, ytr)
            variants = {"raw": p_te,
                        "platt": apply_cal("platt", platt, p_te),
                        "isotonic": apply_cal("isotonic", iso, p_te)}
            for v, pv in variants.items():
                mt = metrics(yte, pv)
                rows.append({"regime": r, "model": m, "calibration": v, **mt})
                frac, mean_p = calibration_curve(yte, np.clip(pv, EPS, 1 - EPS),
                                                 n_bins=10, strategy="quantile")
                for i, (fp, mp) in enumerate(zip(frac, mean_p)):
                    curves.append({"regime": r, "model": m, "calibration": v,
                                   "bin": i, "mean_pred": mp, "frac_pos": fp})
            log(f"  {m:12s} raw      AUC {metrics(yte, variants['raw'])['auc']:.4f} "
                f"Brier {metrics(yte, variants['raw'])['brier']:.5f} "
                f"logloss {metrics(yte, variants['raw'])['log_loss']:.4f} "
                f"PR-AUC {metrics(yte, variants['raw'])['pr_auc']:.4f} "
                f"meanpred {variants['raw'].mean():.3%}")
            for v in ["platt", "isotonic"]:
                mt = metrics(yte, variants[v])
                log(f"  {'':12s} {v:8s} AUC {mt['auc']:.4f} Brier {mt['brier']:.5f} "
                    f"logloss {mt['log_loss']:.4f} PR-AUC {mt['pr_auc']:.4f} "
                    f"meanpred {mt['mean_pred']:.3%}")

    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "phase5_metrics.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / "phase5_calibration_curves.csv", index=False)

    log(f"\n{'=' * 70}\nSUMMARY: Brier (lower better)")
    log(tab.pivot_table(index=["model"], columns=["regime", "calibration"],
                        values="brier").round(5).to_string())
    log("\nSUMMARY: log loss (lower better)")
    log(tab.pivot_table(index=["model"], columns=["regime", "calibration"],
                        values="log_loss").round(4).to_string())
    log("\nSUMMARY: PR-AUC (higher better)")
    log(tab.pivot_table(index=["model"], columns=["regime", "calibration"],
                        values="pr_auc").round(4).to_string())
    log("\nSUMMARY: AUC (Platt is monotone so it should not move; isotonic may)")
    log(tab.pivot_table(index=["model"], columns=["regime", "calibration"],
                        values="auc").round(4).to_string())
    log("\nSUMMARY: mean predicted probability")
    log(tab.pivot_table(index=["model"], columns=["regime", "calibration"],
                        values="mean_pred").round(4).to_string())

    # AUC invariance check for Platt
    bad = []
    for r in REGIMES:
        for m in MODELS:
            a = tab[(tab.regime == r) & (tab.model == m) & (tab.calibration == "raw")]["auc"].iloc[0]
            b = tab[(tab.regime == r) & (tab.model == m) & (tab.calibration == "platt")]["auc"].iloc[0]
            if abs(a - b) > 1e-9:
                bad.append((r, m, a, b))
    log(f"\nPlatt AUC invariance: {'OK' if not bad else 'VIOLATED ' + str(bad)}")

    log("\nwrote ext/output/phase5_metrics.csv, phase5_calibration_curves.csv")
    logf.close()


if __name__ == "__main__":
    main()
