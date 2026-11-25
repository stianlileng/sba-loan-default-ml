"""Phase 2: how much of the paper's result is the seed-42 split?

Repeats the paper's whole chain over 20 seeds. For each seed s, random_state=s
replaces 42 everywhere: the 70/30 stratified split, the size-matched low draw,
and the RF and XGB fits. Regime definitions and the feature build do not change.

Models per seed: base Probit, flexible Probit, RF, XGB. Hyperparameters held
fixed at the paper's tuned values and the phase 1 spline df, as pre-registered.
A retune check on 3 seeds reruns the full 06_tune.py grids to see whether the
picks move.

This runs the PAPER's design on purpose. Comparability between regimes is
handled separately by the fair matched design in 22_fair_design.py; the question
here is narrower: is the published number a lucky split?

Writes ext/output/phase2_*.csv.
"""
import json
import sys
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ext_common as ec
from importlib import import_module

flexmod = import_module("21_flex_benchmarks")
FlexDesign = flexmod.FlexDesign
fit_probit = flexmod.fit_probit

warnings.filterwarnings("ignore")

SEEDS = [42] + list(range(1, 20))          # 20 seeds
RETUNE_SEEDS = [42, 1, 2]
REGIMES = ("high", "low")
MODELS = ["probit", "flex_probit", "rf", "xgb"]
LEAF_GRID = [10, 25, 50, 100, 200]
XGB_DEPTH, XGB_LR, XGB_TREES = [2, 3, 4, 5], [0.03, 0.1], [200, 400, 800]
DF_GRID = [3, 4, 5, 6]
OUT = ec.OUT


def sets_for_seed(X, y, meta, seed):
    """The paper's split and size-matched low draw, with seed in place of 42."""
    X_train, X_test, y_train, y_test = ec.split(X, y, meta, seed=seed)
    return ec.option_b_sets(X_train, y_train, X_test, y_test, meta, seed=seed)


def fit_models(Xtr, ytr, Xte, spline_df, rf_leaf, xgb_par, seed):
    out, diag = {}, {}
    p, g = fit_probit(Xtr, ytr, Xte, "probit")
    out["probit"], diag["probit"] = p, g

    fd = FlexDesign(spline_df).fit(Xtr)
    p, g = fit_probit(fd.transform(Xtr), ytr, fd.transform(Xte), "probit")
    out["flex_probit"], diag["flex_probit"] = p, g

    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=rf_leaf,
                                max_features="sqrt", class_weight="balanced",
                                n_jobs=-1, random_state=seed).fit(Xtr, ytr)
    out["rf"] = rf.predict_proba(Xte)[:, 1]

    spw = (ytr == 0).sum() / (ytr == 1).sum()
    xg = XGBClassifier(**xgb_par, subsample=0.8, colsample_bytree=0.8,
                       scale_pos_weight=spw, eval_metric="auc",
                       n_jobs=-1, random_state=seed).fit(Xtr, ytr)
    out["xgb"] = xg.predict_proba(Xte)[:, 1]
    return out, diag


def retune(Xtr, ytr, tag, log):
    """Rerun the 06_tune.py grids plus the spline df CV on this seed's train set."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []

    t = []
    for leaf in LEAF_GRID:
        rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=leaf,
                                    max_features="sqrt", class_weight="balanced",
                                    n_jobs=-1, random_state=42)
        s = cross_val_score(rf, Xtr, ytr, cv=cv, scoring="roc_auc")
        t.append({"min_leaf": leaf, "cv_auc": s.mean(), "sd": s.std()})
    t = pd.DataFrame(t)
    best = t.loc[t["cv_auc"].idxmax()]
    cut = best["cv_auc"] - best["sd"] / np.sqrt(5)
    rf_leaf = int(t[t["cv_auc"] >= cut].sort_values("min_leaf", ascending=False).iloc[0].min_leaf)
    rows += [{"tag": tag, "what": "rf_leaf", "setting": r.min_leaf, "cv_auc": r.cv_auc}
             for r in t.itertuples()]

    spw = (ytr == 0).sum() / (ytr == 1).sum()
    t = []
    for d, lr, n in product(XGB_DEPTH, XGB_LR, XGB_TREES):
        x = XGBClassifier(n_estimators=n, max_depth=d, learning_rate=lr, subsample=0.8,
                          colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="auc",
                          n_jobs=-1, random_state=42)
        s = cross_val_score(x, Xtr, ytr, cv=cv, scoring="roc_auc")
        t.append({"depth": d, "lr": lr, "trees": n, "cv_auc": s.mean(), "sd": s.std()})
    t = pd.DataFrame(t)
    best = t.loc[t["cv_auc"].idxmax()]
    cut = best["cv_auc"] - best["sd"] / np.sqrt(5)
    ok = t[t["cv_auc"] >= cut].sort_values(["depth", "trees"])
    xgb_par = {"max_depth": int(ok.iloc[0].depth), "learning_rate": float(ok.iloc[0].lr),
               "n_estimators": int(ok.iloc[0].trees)}
    rows += [{"tag": tag, "what": f"xgb_d{r.depth}_lr{r.lr}_n{r.trees}", "setting": np.nan,
              "cv_auc": r.cv_auc} for r in t.itertuples()]

    t = []
    for d in DF_GRID:
        folds = []
        for tr, te in cv.split(Xtr, ytr):
            Xa, Xb, ya, yb = Xtr.iloc[tr], Xtr.iloc[te], ytr.iloc[tr], ytr.iloc[te]
            fd = FlexDesign(d).fit(Xa)
            p, _ = fit_probit(fd.transform(Xa), ya, fd.transform(Xb), "probit")
            folds.append(ec.auc_checked(yb, p))
        t.append({"df": d, "cv_auc": float(np.mean(folds))})
    t = pd.DataFrame(t)
    spline_df = int(t.loc[t["cv_auc"].idxmax(), "df"])
    rows += [{"tag": tag, "what": "spline_df", "setting": r.df, "cv_auc": r.cv_auc}
             for r in t.itertuples()]

    log(f"    {tag}: rf_leaf {rf_leaf} | xgb {xgb_par} | spline_df {spline_df}")
    return {"rf_leaf": rf_leaf, "xgb": xgb_par, "spline_df": spline_df}, rows


def main():
    logf = open(OUT / "phase2_run.log", "w")

    def log(s=""):
        print(s, flush=True)
        logf.write(str(s) + "\n")
        logf.flush()

    ec.write_env("phase2_env.json")
    log("--- rebuild and verify against frozen split ---")
    X, y, meta = ec.build_frame()
    ec.verify_against_frozen(X, y, meta)

    rf_leaf, xgb_par = ec.tuned_params()
    with open(OUT / "phase1_picks.json") as f:
        spline_df = json.load(f)["spline_df"]
    spline_df = {k: int(v) for k, v in spline_df.items()}
    log(f"\nheld fixed: rf_leaf {rf_leaf} | xgb {xgb_par} | spline_df {spline_df}")

    rows = []
    for seed in SEEDS:
        sets = sets_for_seed(X, y, meta, seed)
        for r in REGIMES:
            Xtr, ytr, Xte, yte = sets[r]
            assert not set(Xtr.index) & set(Xte.index), f"seed {seed} {r}: overlap"
            preds, _ = fit_models(Xtr, ytr, Xte, spline_df[r], rf_leaf[r], xgb_par[r], seed)
            for m in MODELS:
                rows.append({"seed": seed, "regime": r, "model": m,
                             "n_train": len(ytr), "def_train": int(ytr.sum()),
                             "n_test": len(yte), "def_test": int(yte.sum()),
                             "auc": ec.auc_rank(yte, preds[m])})
        log(f"  seed {seed} done")
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "phase2_auc_by_seed.csv", index=False)

    # ---- edges ----
    piv = tab.set_index(["seed", "regime", "model"])["auc"]
    ML, BENCH = ["rf", "xgb"], ["probit", "flex_probit"]
    erows = []
    for ml in ML:
        for bm in BENCH:
            e = {}
            for r in REGIMES:
                v = np.array([piv[(s, r, ml)] - piv[(s, r, bm)] for s in SEEDS])
                e[r] = v
                erows.append({"ml": ml, "benchmark": bm, "contrast": r,
                              "mean": v.mean(), "sd": v.std(ddof=1), "min": v.min(),
                              "max": v.max(), "n_pos": int((v > 0).sum()), "n": len(SEEDS)})
            d = e["high"] - e["low"]
            erows.append({"ml": ml, "benchmark": bm, "contrast": "high-low",
                          "mean": d.mean(), "sd": d.std(ddof=1), "min": d.min(),
                          "max": d.max(), "n_pos": int((d > 0).sum()), "n": len(SEEDS)})
    etab = pd.DataFrame(erows)
    etab.to_csv(OUT / "phase2_edges.csv", index=False)

    log(f"\n{'=' * 78}\nEDGES over {len(SEEDS)} seeds (paper design, hyperparameters fixed)")
    for ml in ML:
        for bm in BENCH:
            log(f"\n  {ml.upper()} - {bm}")
            for _, row in etab[(etab.ml == ml) & (etab.benchmark == bm)].iterrows():
                log(f"    {row.contrast:9s} mean {row['mean']:+.4f}  sd {row['sd']:.4f}  "
                    f"min {row['min']:+.4f}  max {row['max']:+.4f}  "
                    f"{row.n_pos}/{row.n} > 0")

    log("\nmean AUC by regime and model")
    log(tab.groupby(["regime", "model"])["auc"].agg(["mean", "std", "min", "max"])
        .round(4).to_string())

    # ---- retune check ----
    log(f"\n{'=' * 78}\nRETUNE CHECK on seeds {RETUNE_SEEDS}")
    trows, picks = [], {}
    for seed in RETUNE_SEEDS:
        sets = sets_for_seed(X, y, meta, seed)
        for r in REGIMES:
            Xtr, ytr = sets[r][0], sets[r][1]
            p, rws = retune(Xtr, ytr, f"seed{seed}/{r}", log)
            picks[f"seed{seed}/{r}"] = p
            trows += rws
    pd.DataFrame(trows).to_csv(OUT / "phase2_retune_grids.csv", index=False)
    with open(OUT / "phase2_retune_picks.json", "w") as f:
        json.dump(picks, f, indent=2)

    log("\nretune picks vs the paper's")
    log(f"  paper: rf_leaf {rf_leaf} | xgb {xgb_par} | spline_df {spline_df}")
    for k, v in picks.items():
        log(f"  {k:14s} rf_leaf {v['rf_leaf']:>3} | xgb {v['xgb']} | spline_df {v['spline_df']}")

    log("\nwrote ext/output/phase2_*")
    logf.close()


if __name__ == "__main__":
    main()
