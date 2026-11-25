"""Phase 1F: the fair matched design (PREREG addendum 2).

Removes the four asymmetries in the paper's high-versus-low comparison:

  1. defaults not matched  (1,129 high vs 737 low in train)
  2. base rates not matched (2.55% vs 1.66%)
  3. different feature sets (47 cols high vs 49 low, from fix_high)
  4. unequal test precision (18,973/484 high vs 114,813/1,911 low)

Both regimes get one common 47-column specification, train sets matched on
loans AND defaults, and test sets reported full and matched. Two anchor
points so nothing depends on which side was resized:

  F-high : 44,270 loans / 1,129 defaults per regime  (low enriched)
  F-low  : 44,270 loans /   737 defaults per regime  (high thinned)

R replicate draws per design. Hyperparameters are retuned per (design, regime)
on replicate 0 by 5-fold CV on training data only with the 1-SE rule, then held
fixed across replicates. No test row is ever used for tuning or matching.

Writes ext/output/phase1f_*.csv.
"""
import json
import pickle
import sys
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ext_common as ec
from importlib import import_module

flexmod = import_module("21_flex_benchmarks")
FlexDesign = flexmod.FlexDesign
fit_probit = flexmod.fit_probit

warnings.filterwarnings("ignore")

R = 10                        # replicate matched draws
B = 1000                      # bootstrap draws
DF_GRID = [3, 4, 5, 6]
C_GRID = np.logspace(-4, 2, 13)
LEAF_GRID = [10, 25, 50, 100, 200]
XGB_DEPTH, XGB_LR, XGB_TREES = [2, 3, 4, 5], [0.03, 0.1], [200, 400, 800]
REGIMES = ("high", "low")
MODELS = ["probit", "flex_probit", "flex_logit", "l2_logit", "rf", "xgb"]
OUT = ec.OUT


def pick_1se(tab, auc="cv_auc", sd="sd", simpler=None):
    best = tab.loc[tab[auc].idxmax()]
    cutoff = best[auc] - best[sd] / np.sqrt(5)
    ok = tab[tab[auc] >= cutoff]
    return ok.sort_values(simpler).iloc[0], float(cutoff)


def cv_sm(X, y, kind, flex_df=None, seed=42):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    out = []
    for tr, te in cv.split(X, y):
        Xa, Xb, ya, yb = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        if flex_df is not None:
            fd = FlexDesign(flex_df).fit(Xa)
            Xa, Xb = fd.transform(Xa), fd.transform(Xb)
        p, _ = fit_probit(Xa, ya, Xb, kind=kind)
        out.append(ec.auc_checked(yb, p))
    return float(np.mean(out)), float(np.std(out))


def cv_l2(X, y, flex_df, C, seed=42):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    out = []
    for tr, te in cv.split(X, y):
        Xa, Xb, ya, yb = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        fd = FlexDesign(flex_df).fit(Xa)
        Xa, Xb = fd.transform(Xa), fd.transform(Xb)
        sc = StandardScaler().fit(Xa)
        m = LogisticRegression(penalty="l2", C=C, solver="lbfgs", max_iter=5000,
                               class_weight=None).fit(sc.transform(Xa), ya)
        out.append(ec.auc_checked(yb, m.predict_proba(sc.transform(Xb))[:, 1]))
    return float(np.mean(out)), float(np.std(out))


def tune(Xtr, ytr, tag, log):
    """Full retune on this matched training set. CV on train only."""
    picks = {}
    rows = []

    t = pd.DataFrame([dict(zip(("df", "cv_auc", "sd"), (d,) + cv_sm(Xtr, ytr, "probit", d)))
                      for d in DF_GRID])
    picks["spline_df"] = int(t.loc[t["cv_auc"].idxmax(), "df"])
    rows += [{"tag": tag, "what": "spline_df", "value": r.df, "cv_auc": r.cv_auc, "sd": r.sd}
             for r in t.itertuples()]
    log(f"    spline df CV: " + " ".join(f"df{r.df}={r.cv_auc:.4f}" for r in t.itertuples())
        + f" -> {picks['spline_df']}")

    t = pd.DataFrame([dict(zip(("C", "cv_auc", "sd"),
                               (C,) + cv_l2(Xtr, ytr, picks["spline_df"], C))) for C in C_GRID])
    picks["l2_C"] = float(t.loc[t["cv_auc"].idxmax(), "C"])
    rows += [{"tag": tag, "what": "l2_C", "value": r.C, "cv_auc": r.cv_auc, "sd": r.sd}
             for r in t.itertuples()]
    log(f"    L2 C -> {picks['l2_C']:.4g}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    t = []
    for leaf in LEAF_GRID:
        rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=leaf,
                                    max_features="sqrt", class_weight="balanced",
                                    n_jobs=-1, random_state=42)
        s = cross_val_score(rf, Xtr, ytr, cv=cv, scoring="roc_auc")
        t.append({"min_leaf": leaf, "cv_auc": s.mean(), "sd": s.std()})
    t = pd.DataFrame(t)
    p, _ = pick_1se(t, simpler="min_leaf")
    picks["rf_leaf"] = int(p.min_leaf)
    rows += [{"tag": tag, "what": "rf_leaf", "value": r.min_leaf, "cv_auc": r.cv_auc, "sd": r.sd}
             for r in t.itertuples()]
    log(f"    RF leaf -> {picks['rf_leaf']}")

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
    cutoff = best["cv_auc"] - best["sd"] / np.sqrt(5)
    ok = t[t["cv_auc"] >= cutoff].sort_values(["depth", "trees"])
    p = ok.iloc[0]
    picks["xgb"] = {"max_depth": int(p.depth), "learning_rate": float(p.lr),
                    "n_estimators": int(p.trees)}
    rows += [{"tag": tag, "what": f"xgb_d{r.depth}_lr{r.lr}_n{r.trees}", "value": np.nan,
              "cv_auc": r.cv_auc, "sd": r.sd} for r in t.itertuples()]
    log(f"    XGB -> {picks['xgb']}")
    return picks, rows


def fit_all(Xtr, ytr, Xte, picks):
    """Fit the six models and return test probabilities. Train only, test scored once."""
    d = picks["spline_df"]
    fd = FlexDesign(d).fit(Xtr)
    Ftr, Fte = fd.transform(Xtr), fd.transform(Xte)
    out, diag = {}, {}

    p, g = fit_probit(Xtr, ytr, Xte, "probit")
    out["probit"], diag["probit"] = p, g
    p, g = fit_probit(Ftr, ytr, Fte, "probit")
    out["flex_probit"], diag["flex_probit"] = p, g
    p, g = fit_probit(Ftr, ytr, Fte, "logit")
    out["flex_logit"], diag["flex_logit"] = p, g

    sc = StandardScaler().fit(Ftr)
    m = LogisticRegression(penalty="l2", C=picks["l2_C"], solver="lbfgs", max_iter=5000,
                           class_weight=None).fit(sc.transform(Ftr), ytr)
    out["l2_logit"] = m.predict_proba(sc.transform(Fte))[:, 1]

    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=picks["rf_leaf"],
                                max_features="sqrt", class_weight="balanced",
                                n_jobs=-1, random_state=42).fit(Xtr, ytr)
    out["rf"] = rf.predict_proba(Xte)[:, 1]

    spw = (ytr == 0).sum() / (ytr == 1).sum()
    xg = XGBClassifier(**picks["xgb"], subsample=0.8, colsample_bytree=0.8,
                       scale_pos_weight=spw, eval_metric="auc",
                       n_jobs=-1, random_state=42).fit(Xtr, ytr)
    out["xgb"] = xg.predict_proba(Xte)[:, 1]
    return out, diag


def main():
    logf = open(OUT / "phase1f_run.log", "w")

    def log(s=""):
        print(s, flush=True)
        logf.write(str(s) + "\n")
        logf.flush()

    ec.write_env("phase1f_env.json")
    log("--- rebuild and verify against frozen split ---")
    X, y, meta = ec.build_frame()
    X_train, X_test, y_train, y_test = ec.verify_against_frozen(X, y, meta)

    # regime pools, common specification for BOTH regimes
    reg_tr = meta.loc[X_train.index, "regime"]
    reg_te = meta.loc[X_test.index, "regime"]
    pool_tr, pool_te = {}, {}
    for r in REGIMES:
        m = (reg_tr == r).values
        pool_tr[r] = (ec.common_spec(X_train[m].drop(columns="high_rate")), y_train[m])
        m = (reg_te == r).values
        pool_te[r] = (ec.common_spec(X_test[m].drop(columns="high_rate")), y_test[m])

    cols = list(pool_tr["high"][0].columns)
    for r in REGIMES:
        assert list(pool_tr[r][0].columns) == cols, f"{r} train columns differ"
        assert list(pool_te[r][0].columns) == cols, f"{r} test columns differ"
    log(f"common specification: {len(cols)} columns, identical in both regimes")
    for r in REGIMES:
        Xp, yp = pool_tr[r]
        Xq, yq = pool_te[r]
        log(f"  {r:4s} train pool {len(yp):>7,} / {int(yp.sum()):>5,} def "
            f"| test pool {len(yq):>7,} / {int(yq.sum()):>5,} def")

    # ---- the two matched designs ----
    # Loan count is 43,000, not the paper's 44,270. Reason: the high train pool
    # holds 44,270 loans of which 1,129 are defaults, so only 43,141 are
    # non-defaults. A 44,270-loan set with just 737 defaults would need 43,533
    # non-defaults, which does not exist. 43,000 is feasible for both designs
    # and both regimes with slack left over, so the replicate draws still vary.
    # Using one loan count for both designs means F-high vs F-low isolates the
    # event count and nothing else.
    n_loans = 43000
    DESIGNS = {"F-high": 1129, "F-low": 737}
    te_loans, te_def = 18973, 484          # high test, the smaller side
    log(f"\nmatched train: {n_loans:,} loans per regime; "
        f"defaults {DESIGNS} | matched test: {te_loans:,} / {te_def}")

    all_rows, tune_rows, diag_rows = [], [], []
    picks_store = {}
    preds_store = {}

    for design, n_def in DESIGNS.items():
        log(f"\n{'=' * 70}\nDESIGN {design}: {n_loans:,} loans / {n_def:,} defaults per regime")
        for r in REGIMES:
            Xp, yp = pool_tr[r]
            Xtr0, ytr0 = ec.matched_subset(Xp, yp, n_loans, n_def, seed=0)
            log(f"  tuning {design}/{r} on replicate 0 "
                f"({len(ytr0):,} loans, {int(ytr0.sum()):,} def, rate {ytr0.mean():.4%})")
            picks, rows = tune(Xtr0, ytr0, f"{design}/{r}", log)
            picks_store[(design, r)] = picks
            tune_rows += rows

        for rep in range(R):
            for r in REGIMES:
                Xp, yp = pool_tr[r]
                Xtr, ytr = ec.matched_subset(Xp, yp, n_loans, n_def, seed=rep)
                assert len(ytr) == n_loans and int(ytr.sum()) == n_def
                Xq, yq = pool_te[r]
                assert not set(Xtr.index) & set(Xq.index), "train/test overlap"

                picks = picks_store[(design, r)]
                p_full, diag = fit_all(Xtr, ytr, Xq, picks)
                if rep == 0:
                    # keep replicate 0 only, float32: storing all R replicates
                    # for both designs would be a ~220 MB pickle
                    preds_store[(design, r)] = {
                        "y": np.asarray(yq, dtype=np.int8),
                        **{m: np.asarray(v, dtype=np.float32) for m, v in p_full.items()}}
                for m, g in diag.items():
                    diag_rows.append({"design": design, "rep": rep, "regime": r, "model": m, **g})

                # matched test subsample (same loans/defaults in both regimes)
                pos = ec.matched_draw(yq, te_loans, te_def, seed=1000 + rep)
                for m in MODELS:
                    all_rows.append({"design": design, "rep": rep, "regime": r, "model": m,
                                     "test": "full",
                                     "auc": ec.auc_rank(yq, p_full[m])})
                    all_rows.append({"design": design, "rep": rep, "regime": r, "model": m,
                                     "test": "matched",
                                     "auc": ec.auc_rank(np.asarray(yq)[pos], p_full[m][pos])})
            log(f"  rep {rep} done", )

    auc_tab = pd.DataFrame(all_rows)
    auc_tab.to_csv(OUT / "phase1f_auc_by_rep.csv", index=False)
    pd.DataFrame(tune_rows).to_csv(OUT / "phase1f_tuning.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(OUT / "phase1f_fit_diagnostics.csv", index=False)
    with open(OUT / "phase1f_picks.json", "w") as f:
        json.dump({f"{d}|{r}": v for (d, r), v in picks_store.items()}, f, indent=2, default=str)
    with open(OUT / "phase1f_preds.pkl", "wb") as f:
        pickle.dump(preds_store, f)

    # ---- edges ----
    log(f"\n{'=' * 70}\nEDGES (mean over {R} replicates)")
    ML = ["rf", "xgb"]
    BENCH = ["probit", "flex_probit", "flex_logit", "l2_logit"]
    edge_rows = []
    piv = auc_tab.set_index(["design", "rep", "regime", "model", "test"])["auc"]
    for design in DESIGNS:
        for test in ["full", "matched"]:
            for ml in ML:
                for bm in BENCH:
                    e = {}
                    for r in REGIMES:
                        v = np.array([piv[(design, rep, r, ml, test)] - piv[(design, rep, r, bm, test)]
                                      for rep in range(R)])
                        e[r] = v
                        edge_rows.append({"design": design, "test": test, "ml": ml,
                                          "benchmark": bm, "contrast": r,
                                          "mean": v.mean(), "sd": v.std(ddof=1),
                                          "min": v.min(), "max": v.max(),
                                          "n_pos": int((v > 0).sum()), "R": R})
                    d = e["high"] - e["low"]
                    edge_rows.append({"design": design, "test": test, "ml": ml,
                                      "benchmark": bm, "contrast": "high-low",
                                      "mean": d.mean(), "sd": d.std(ddof=1),
                                      "min": d.min(), "max": d.max(),
                                      "n_pos": int((d > 0).sum()), "R": R})
    edge_tab = pd.DataFrame(edge_rows)
    edge_tab.to_csv(OUT / "phase1f_edges.csv", index=False)

    for design in DESIGNS:
        for test in ["full", "matched"]:
            log(f"\n{design} / {test} test")
            for ml in ML:
                for bm in BENCH:
                    t = edge_tab[(edge_tab.design == design) & (edge_tab.test == test)
                                 & (edge_tab.ml == ml) & (edge_tab.benchmark == bm)]
                    s = "  ".join(
                        f"{row.contrast} {row['mean']:+.4f} (sd {row['sd']:.4f}, "
                        f"{row.n_pos}/{R}>0)" for _, row in t.iterrows())
                    log(f"  {ml.upper():4s}-{bm:12s} {s}")

    # ---- paired bootstrap CIs on replicate 0 ----
    # The replicate spread above is matching noise. This is test-sampling
    # noise, on the matched test sets so both regimes carry equal precision.
    log(f"\n{'=' * 70}\nPAIRED BOOTSTRAP on replicate 0, matched test sets (B={B}, seed 42)")
    boot_rows = []
    for design in DESIGNS:
        pos = {r: ec.matched_draw(preds_store[(design, r)]["y"], te_loans, te_def, seed=1000)
               for r in REGIMES}
        sub = {r: {m: preds_store[(design, r)][m][pos[r]] for m in MODELS} for r in REGIMES}
        for r in REGIMES:
            sub[r]["y"] = preds_store[(design, r)]["y"][pos[r]]
        idx = ec.boot_indices({r: te_loans for r in REGIMES}, B=B, seed=42, order=REGIMES)
        draws = {}
        for r in REGIMES:
            a = {m: np.empty(B) for m in MODELS}
            for b in range(B):
                ib = idx[r][b]
                yb = sub[r]["y"][ib]
                for m in MODELS:
                    a[m][b] = ec.auc_rank(yb, sub[r][m][ib])
            draws[r] = a
        for ml in ML:
            for bm in BENCH:
                e = {}
                for r in REGIMES:
                    pt = ec.auc_rank(sub[r]["y"], sub[r][ml]) - ec.auc_rank(sub[r]["y"], sub[r][bm])
                    arr = draws[r][ml] - draws[r][bm]
                    e[r] = arr
                    lo, hi = ec.pct_ci(arr)
                    boot_rows.append({"design": design, "ml": ml, "benchmark": bm,
                                      "contrast": r, "edge": pt, "ci_lo": lo, "ci_hi": hi,
                                      "share_le_0": float((arr <= 0).mean())})
                d = e["high"] - e["low"]
                pt = (ec.auc_rank(sub["high"]["y"], sub["high"][ml])
                      - ec.auc_rank(sub["high"]["y"], sub["high"][bm])
                      - ec.auc_rank(sub["low"]["y"], sub["low"][ml])
                      + ec.auc_rank(sub["low"]["y"], sub["low"][bm]))
                lo, hi = ec.pct_ci(d)
                boot_rows.append({"design": design, "ml": ml, "benchmark": bm,
                                  "contrast": "high-low", "edge": pt, "ci_lo": lo, "ci_hi": hi,
                                  "share_le_0": float((d <= 0).mean())})
    boot_tab = pd.DataFrame(boot_rows)
    boot_tab.to_csv(OUT / "phase1f_bootstrap.csv", index=False)
    for design in DESIGNS:
        log(f"\n{design}, matched test, replicate 0")
        for ml in ML:
            for bm in BENCH:
                t = boot_tab[(boot_tab.design == design) & (boot_tab.ml == ml)
                             & (boot_tab.benchmark == bm)]
                s = "  ".join(f"{row.contrast} {row.edge:+.4f} [{row.ci_lo:+.4f}, {row.ci_hi:+.4f}]"
                              for _, row in t.iterrows())
                log(f"  {ml.upper():4s}-{bm:12s} {s}")

    # mean AUC table
    mt = auc_tab.groupby(["design", "test", "regime", "model"])["auc"].agg(["mean", "std"])
    mt.to_csv(OUT / "phase1f_auc_summary.csv")
    log("\nmean test AUC by design/test/regime/model")
    log(mt.round(4).to_string())
    log("\nwrote ext/output/phase1f_*")
    logf.close()


if __name__ == "__main__":
    main()
