"""Phase 1: stronger linear-index benchmarks against the paper's RF and XGB.

Models, all on the paper's seed-42 train/test sets:
  B0  base Probit            (the paper's benchmark, recomputed)
  B1  flexible Probit        (B-splines on rate and log_loan_amt + 3 interactions)
  B2  plain Logit            (same expanded features as B1)
  B3  L2-penalized Logit     (same expanded features, C by CV)

Spline df from {3,4,5,6} and the L2 penalty C are picked by 5-fold CV AUC on the
regime's TRAINING set only. The "best linear index" per regime is whichever of
B0..B3 has the highest mean CV AUC on train. Test is scored once.

RF and XGB predictions are the paper's frozen tuned ones from
optionB_tuned_results.pkl, so the comparison is against the published numbers.

Design is pre-registered in ext/PREREG.md. Writes ext/output/phase1_*.csv.
"""
import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.linalg import qr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import SplineTransformer, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ext_common as ec

warnings.filterwarnings("ignore")

DF_GRID = [3, 4, 5, 6]
C_GRID = np.logspace(-4, 2, 13)
B = 1000
SPLINE_VARS = ["rate", "log_loan_amt"]
OUT = ec.OUT
OUT.mkdir(parents=True, exist_ok=True)


# ---------------- expanded design matrix ----------------
class FlexDesign:
    """B-spline bases for rate and log_loan_amt plus the three pre-registered
    interactions. Knots, the centering constant and the column scaling are all
    fit on training rows only.

    Two numerical details, both span-preserving, so the fitted index and every
    AUC are mathematically unchanged:

      1. log_loan_amt is centred at its training mean before being multiplied
         into the rate basis. Uncentred, log_loan_amt sits around 12 to 14, so
         B_rate * log_loan_amt is nearly a rescaling of B_rate itself and the
         two blocks are almost collinear. Centring removes that, and since
         B_rate is already a regressor the column space does not change.
      2. The generated spline and interaction columns are z-scored on train.
         With an intercept in the model this is an affine change of basis, so
         again predictions are identical, but the coefficients stop blowing up.

    Without these the high-regime fit converged with max|coef| around 190 to
    420, which trips the pre-registered instability flag even though the
    predictions were fine.
    """

    def __init__(self, df):
        self.df = df
        self.st = {}
        self.lla_mean = None
        self.mu = None
        self.sd = None

    def _raw(self, X):
        parts = [X.drop(columns=SPLINE_VARS)]          # base features, linear
        bases = {}
        for v in SPLINE_VARS:
            Bv = self.st[v].transform(X[[v]].astype(float).to_numpy())
            assert Bv.shape[1] == self.df, f"{v}: {Bv.shape[1]} cols, expected {self.df}"
            bases[v] = Bv
        lla_c = X[["log_loan_amt"]].to_numpy(dtype=float) - self.lla_mean
        gen = {}
        for v in SPLINE_VARS:
            gen[f"s_{v}"] = bases[v]
        gen["i_ratexvar"] = bases["rate"] * X[["variable_rate"]].to_numpy(dtype=float)
        gen["i_ratexlla"] = bases["rate"] * lla_c
        gen["i_llaxcoll"] = bases["log_loan_amt"] * X[["collateral"]].to_numpy(dtype=float)
        for tag, M in gen.items():
            parts.append(pd.DataFrame(M, index=X.index,
                                      columns=[f"{tag}_{i}" for i in range(self.df)]))
        return pd.concat(parts, axis=1).astype(float)

    def fit(self, X):
        for v in SPLINE_VARS:
            st = SplineTransformer(n_knots=self.df - 1, degree=3, include_bias=False,
                                   knots="quantile", extrapolation="constant")
            st.fit(X[[v]].astype(float).to_numpy())
            self.st[v] = st
        self.lla_mean = float(X["log_loan_amt"].astype(float).mean())
        raw = self._raw(X)
        self.gen_cols = [c for c in raw.columns if c.startswith(("s_", "i_"))]
        self.mu = raw[self.gen_cols].mean()
        self.sd = raw[self.gen_cols].std().replace(0.0, 1.0)
        return self

    def transform(self, X):
        out = self._raw(X)
        out[self.gen_cols] = (out[self.gen_cols] - self.mu) / self.sd
        return out


def drop_degenerate(Xtr):
    """Training-set non-constant columns, same rule as 05_optionB.py."""
    return [c for c in Xtr.columns if Xtr[c].nunique() > 1]


def drop_aliased(Xtr, keep, tol=1e-7):
    """Drop columns that are (near) linear combinations of the others.

    The spline interaction blocks are badly conditioned: B_rate * variable_rate
    equals B_rate on the 85 percent of loans that are variable-rate, so that
    block is nearly a copy of the main effect. Unpenalised MLE then returns
    enormous offsetting coefficients even though the fitted index is fine.

    Pivoted QR on the standardised design picks a maximal well-conditioned
    subset. Dropping the rest does not change the column space, so the fitted
    values and every AUC are unchanged; only the coefficients become readable.
    """
    A = Xtr[keep].astype(float).to_numpy()
    A = np.column_stack([np.ones(len(A)), A])
    sd = A.std(axis=0)
    sd[sd == 0] = 1.0
    As = (A - A.mean(axis=0)) / sd
    As[:, 0] = 1.0
    _, R, piv = qr(As, mode="economic", pivoting=True)
    d = np.abs(np.diag(R))
    rank = int((d > tol * d[0]).sum()) if d[0] > 0 else 1
    sel = sorted(piv[:rank])
    kept = [keep[i - 1] for i in sel if i > 0]
    return kept, len(keep) - len(kept)


def fit_probit(Xtr, ytr, Xte, kind="probit"):
    """statsmodels Probit/Logit. Returns (test prob, diagnostics dict).

    Follows the PREREG failure handling: fit, and if the result is unstable
    (non-convergent or max|coef| > 20) drop aliased columns and refit once.
    """
    Model = sm.Probit if kind == "probit" else sm.Logit
    keep = drop_degenerate(Xtr)

    def _fit(cols):
        A = sm.add_constant(Xtr[cols].astype(float))
        res = Model(ytr, A).fit(disp=0, maxiter=200)
        p = res.predict(sm.add_constant(Xte[cols].astype(float), has_constant="add"))
        return res, np.asarray(p, dtype=float)

    res, p = _fit(keep)
    n_aliased, refit = 0, False
    unstable = (not res.mle_retvals["converged"]) or float(np.abs(res.params).max()) > 20
    if unstable:
        keep2, n_aliased = drop_aliased(Xtr, keep)
        if n_aliased > 0:
            res, p = _fit(keep2)
            keep, refit = keep2, True

    diag = {"converged": bool(res.mle_retvals["converged"]),
            "max_abs_coef": float(np.abs(res.params).max()),
            "n_params": int(len(res.params)),
            "pseudo_r2": float(res.prsquared),
            "n_aliased_dropped": int(n_aliased),
            "refit_after_alias_drop": bool(refit)}
    return p, diag


def cv_auc_statsmodels(X, y, kind, flex_df=None, seed=42):
    """5-fold CV AUC. Splines refit inside each fold on the fold's train rows."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    aucs = []
    for tr, te in cv.split(X, y):
        Xa, Xb = X.iloc[tr], X.iloc[te]
        ya, yb = y.iloc[tr], y.iloc[te]
        if flex_df is not None:
            fd = FlexDesign(flex_df).fit(Xa)
            Xa, Xb = fd.transform(Xa), fd.transform(Xb)
        assert not set(Xa.index) & set(Xb.index), "CV fold overlap"
        p, _ = fit_probit(Xa, ya, Xb, kind=kind)
        aucs.append(ec.auc_checked(yb, p))
    return float(np.mean(aucs)), float(np.std(aucs))


def cv_auc_l2(X, y, flex_df, C, seed=42):
    """5-fold CV AUC for the L2 logit. Splines and scaler refit per fold."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    aucs = []
    for tr, te in cv.split(X, y):
        Xa, Xb = X.iloc[tr], X.iloc[te]
        ya, yb = y.iloc[tr], y.iloc[te]
        fd = FlexDesign(flex_df).fit(Xa)
        Xa, Xb = fd.transform(Xa), fd.transform(Xb)
        sc = StandardScaler().fit(Xa)
        m = LogisticRegression(penalty="l2", C=C, solver="lbfgs", max_iter=5000,
                               class_weight=None).fit(sc.transform(Xa), ya)
        aucs.append(ec.auc_checked(yb, m.predict_proba(sc.transform(Xb))[:, 1]))
    return float(np.mean(aucs)), float(np.std(aucs))


def pick_1se(tab, col_auc="cv_auc", col_sd="sd", simpler="df"):
    best = tab.loc[tab[col_auc].idxmax()]
    cutoff = best[col_auc] - best[col_sd] / np.sqrt(5)
    ok = tab[tab[col_auc] >= cutoff]
    return int(ok.sort_values(simpler).iloc[0][simpler]), float(cutoff)


def main():
    env = ec.write_env("phase1_env.json")
    print("env:", json.dumps(env, indent=2))

    print("\n--- rebuild and verify against frozen split ---")
    X, y, meta = ec.build_frame()
    X_train, X_test, y_train, y_test = ec.verify_against_frozen(X, y, meta)
    sets = ec.option_b_sets(X_train, y_train, X_test, y_test, meta)

    for name, (Xtr, ytr, Xte, yte) in sets.items():
        assert not set(Xtr.index) & set(Xte.index), f"{name}: train/test overlap"
        print(f"{name}: train {Xtr.shape} ({int(ytr.sum())} def) | "
              f"test {Xte.shape} ({int(yte.sum())} def)")

    # ---------- frozen ML predictions ----------
    with open(ec.ROOT / "optionB_tuned_results.pkl", "rb") as f:
        frozen = pickle.load(f)["results"]

    # ---------- CV: spline df ----------
    print("\n--- CV for spline df (train only) ---")
    df_rows = []
    for name, (Xtr, ytr, _, _) in sets.items():
        for d in DF_GRID:
            m, s = cv_auc_statsmodels(Xtr, ytr, "probit", flex_df=d)
            df_rows.append({"regime": name, "df": d, "cv_auc": m, "sd": s})
            print(f"  {name} df={d}: CV AUC {m:.4f} (sd {s:.4f})", flush=True)
    df_tab = pd.DataFrame(df_rows)
    df_tab.to_csv(OUT / "phase1_cv_spline_df.csv", index=False)

    df_pick, df_pick_1se = {}, {}
    for name in sets:
        t = df_tab[df_tab["regime"] == name]
        df_pick[name] = int(t.loc[t["cv_auc"].idxmax(), "df"])
        df_pick_1se[name], cut = pick_1se(t.copy())
        print(f"  {name}: best df {df_pick[name]} | 1-SE df {df_pick_1se[name]} (cutoff {cut:.4f})")

    # ---------- CV: L2 penalty ----------
    print("\n--- CV for L2 penalty C (train only) ---")
    c_rows = []
    for name, (Xtr, ytr, _, _) in sets.items():
        for C in C_GRID:
            m, s = cv_auc_l2(Xtr, ytr, df_pick[name], C)
            c_rows.append({"regime": name, "C": C, "cv_auc": m, "sd": s})
            print(f"  {name} C={C:.4g}: CV AUC {m:.4f}", flush=True)
    c_tab = pd.DataFrame(c_rows)
    c_tab.to_csv(OUT / "phase1_cv_l2_C.csv", index=False)
    c_pick = {n: float(c_tab[c_tab["regime"] == n].loc[
        c_tab[c_tab["regime"] == n]["cv_auc"].idxmax(), "C"]) for n in sets}
    print("  picked C:", {k: f"{v:.4g}" for k, v in c_pick.items()})

    # ---------- CV AUC for all four benchmarks, to pick the best linear index ----------
    print("\n--- CV AUC per benchmark (train only) ---")
    cv_rows = []
    for name, (Xtr, ytr, _, _) in sets.items():
        m0, s0 = cv_auc_statsmodels(Xtr, ytr, "probit")
        m1 = df_tab[(df_tab.regime == name) & (df_tab["df"] == df_pick[name])].iloc[0]
        m2, s2 = cv_auc_statsmodels(Xtr, ytr, "logit", flex_df=df_pick[name])
        m3, s3 = cv_auc_l2(Xtr, ytr, df_pick[name], c_pick[name])
        cv_rows += [
            {"regime": name, "model": "B0_probit", "cv_auc": m0, "sd": s0},
            {"regime": name, "model": "B1_flex_probit", "cv_auc": float(m1.cv_auc), "sd": float(m1.sd)},
            {"regime": name, "model": "B2_flex_logit", "cv_auc": m2, "sd": s2},
            {"regime": name, "model": "B3_l2_logit", "cv_auc": m3, "sd": s3},
        ]
        for r in cv_rows[-4:]:
            print(f"  {name} {r['model']:16s} CV AUC {r['cv_auc']:.4f}")
    cv_tab = pd.DataFrame(cv_rows)
    cv_tab.to_csv(OUT / "phase1_cv_benchmarks.csv", index=False)
    best_lin = {n: cv_tab[cv_tab.regime == n].loc[
        cv_tab[cv_tab.regime == n]["cv_auc"].idxmax(), "model"] for n in sets}
    print("  best linear index by train CV:", best_lin)

    # ---------- final fits, score test once ----------
    print("\n--- final fits, test scored once ---")
    preds, diags = {}, []
    for name, (Xtr, ytr, Xte, yte) in sets.items():
        d = df_pick[name]
        fd = FlexDesign(d).fit(Xtr)
        Ftr, Fte = fd.transform(Xtr), fd.transform(Xte)

        p0, g0 = fit_probit(Xtr, ytr, Xte, "probit")
        p1, g1 = fit_probit(Ftr, ytr, Fte, "probit")
        p2, g2 = fit_probit(Ftr, ytr, Fte, "logit")
        sc = StandardScaler().fit(Ftr)
        m3 = LogisticRegression(penalty="l2", C=c_pick[name], solver="lbfgs",
                                max_iter=5000, class_weight=None).fit(sc.transform(Ftr), ytr)
        p3 = m3.predict_proba(sc.transform(Fte))[:, 1]

        preds[name] = {"y": np.asarray(yte), "B0_probit": p0, "B1_flex_probit": p1,
                       "B2_flex_logit": p2, "B3_l2_logit": p3,
                       "rf": np.asarray(frozen[name]["rf"]),
                       "xgb": np.asarray(frozen[name]["xgb"]),
                       "paper_probit": np.asarray(frozen[name]["probit"])}
        for tag, g in [("B1_flex_probit", g1), ("B2_flex_logit", g2), ("B0_probit", g0)]:
            g = dict(g); g.update({"regime": name, "model": tag, "spline_df": d})
            diags.append(g)
            flag = "" if g["converged"] and g["max_abs_coef"] <= 20 else "  <-- FLAG"
            print(f"  {name} {tag:16s} conv={g['converged']} "
                  f"max|coef|={g['max_abs_coef']:.2f} k={g['n_params']}{flag}")
        # B0 must reproduce the paper's probit. The two fits are separate
        # statsmodels MLE runs, so they agree to the optimiser's tolerance
        # (~1e-7 on a probability), not to machine precision. What has to match
        # exactly at reporting precision is the AUC.
        dd = np.abs(p0 - preds[name]["paper_probit"]).max()
        a_new = ec.auc_checked(yte, p0)
        a_old = ec.auc_checked(yte, preds[name]["paper_probit"])
        print(f"  {name} B0 vs paper probit: max pred diff {dd:.2e} | "
              f"AUC {a_new:.6f} vs {a_old:.6f}")
        assert dd < 1e-5, "recomputed base Probit does not match the paper's"
        assert abs(a_new - a_old) < 1e-6, "base Probit AUC does not match the paper's"
    pd.DataFrame(diags).to_csv(OUT / "phase1_fit_diagnostics.csv", index=False)

    # ---------- test AUCs ----------
    MODELS = ["B0_probit", "B1_flex_probit", "B2_flex_logit", "B3_l2_logit", "rf", "xgb"]
    auc_rows = []
    for name in sets:
        for m in MODELS:
            auc_rows.append({"regime": name, "model": m,
                             "test_auc": ec.auc_checked(preds[name]["y"], preds[name][m])})
    auc_tab = pd.DataFrame(auc_rows)
    auc_tab.to_csv(OUT / "phase1_test_auc.csv", index=False)
    print("\n--- test AUC ---")
    print(auc_tab.pivot(index="model", columns="regime", values="test_auc").round(4).to_string())

    # ---------- paired bootstrap, paper's draws ----------
    print("\n--- paired bootstrap (B=1000, seed 42, paper's draw order) ---")
    n_by = {k: len(preds[k]["y"]) for k in ["high", "low"]}
    idx = ec.boot_indices(n_by, B=B, seed=42, order=("high", "low"))

    ML = ["rf", "xgb"]
    BENCH = ["B0_probit", "B1_flex_probit", "B2_flex_logit", "B3_l2_logit"]
    draws = {}
    for name in ["high", "low"]:
        y = preds[name]["y"]
        I = idx[name]
        a = {m: np.empty(B) for m in MODELS}
        for b in range(B):
            ib = I[b]
            yb = y[ib]
            for m in MODELS:
                a[m][b] = ec.auc_rank(yb, preds[name][m][ib])
        draws[name] = a

    # self-check: frozen RF - Probit CI must come back
    chk = draws["high"]["rf"] - draws["high"]["B0_probit"]
    lo, hi = ec.pct_ci(chk)
    pt = (ec.auc_checked(preds["high"]["y"], preds["high"]["rf"])
          - ec.auc_checked(preds["high"]["y"], preds["high"]["B0_probit"]))
    print(f"  CHECK RF-Probit high {pt:+.4f} [{lo:+.4f}, {hi:+.4f}] "
          f"(paper: +0.020 [+0.011, +0.029])")

    rows = []
    for ml in ML:
        for bm in BENCH:
            e = {}
            for name in ["high", "low"]:
                pt = (ec.auc_checked(preds[name]["y"], preds[name][ml])
                      - ec.auc_checked(preds[name]["y"], preds[name][bm]))
                arr = draws[name][ml] - draws[name][bm]
                lo, hi = ec.pct_ci(arr)
                e[name] = (pt, lo, hi, arr)
                rows.append({"ml": ml, "benchmark": bm, "contrast": name, "edge": pt,
                             "ci_lo": lo, "ci_hi": hi,
                             "share_le_0": float((arr <= 0).mean())})
            arr = e["high"][3] - e["low"][3]
            lo, hi = ec.pct_ci(arr)
            rows.append({"ml": ml, "benchmark": bm, "contrast": "high-low",
                         "edge": e["high"][0] - e["low"][0], "ci_lo": lo, "ci_hi": hi,
                         "share_le_0": float((arr <= 0).mean())})
    edge_tab = pd.DataFrame(rows)
    edge_tab["best_linear_high"] = best_lin["high"]
    edge_tab["best_linear_low"] = best_lin["low"]
    edge_tab.to_csv(OUT / "phase1_edges.csv", index=False)

    print("\n--- edges (ML minus benchmark) ---")
    for ml in ML:
        for bm in BENCH:
            t = edge_tab[(edge_tab.ml == ml) & (edge_tab.benchmark == bm)]
            s = "  ".join(f"{r.contrast} {r.edge:+.4f} [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]"
                          for r in t.itertuples())
            print(f"  {ml.upper():4s} - {bm:16s} {s}")

    with open(OUT / "phase1_picks.json", "w") as f:
        json.dump({"spline_df": df_pick, "spline_df_1se": df_pick_1se,
                   "l2_C": c_pick, "best_linear_index": best_lin,
                   "B": B, "seed": 42}, f, indent=2)
    with open(ec.OUT / "phase1_preds.pkl", "wb") as f:
        pickle.dump({"preds": preds, "df_pick": df_pick, "c_pick": c_pick}, f)
    print("\nwrote ext/output/phase1_*.csv, phase1_picks.json, phase1_preds.pkl")


if __name__ == "__main__":
    main()
