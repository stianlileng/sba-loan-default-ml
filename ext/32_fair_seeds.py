"""Phase 1F x Phase 2: the fair matched design across 20 split seeds.

Why this script exists. Two earlier results point in opposite directions:

  Phase 2  varies the 70/30 split over 20 seeds on the paper's design and finds
           the edge shrinks: RF-Probit high-low mean +0.0071 against the paper's
           +0.0095, because seed 42 happens to give the worst high-regime Probit
           of all 20 seeds.

  Phase 1F matches loans, defaults, base rate and features and finds the edge
           grows: RF-Probit high-low +0.0120, positive in 10 of 10 replicates.
           But 1F varied only the matched draw. It sat on the paper's single
           seed-42 split, so it says nothing about split randomness.

Neither is the number to quote. This runs the fair matched design over the same
20 split seeds, so both sources of randomness move at once. That is the headline
estimate.

Per seed s: split with random_state=s, build regime pools on the common
47-column specification, draw matched training sets from that seed's own
training pool, fit, and score that seed's test loans (full and matched).

Hyperparameters are held at the fair-design retuned picks from
ext/output/phase1f_picks.json, fixed across seeds, the same way the paper tunes
once. Tuning per seed would be 20x the cost and would not change what this
measures.

Writes ext/output/phase1fs_*.csv.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ext_common as ec
from importlib import import_module

flexmod = import_module("21_flex_benchmarks")
FlexDesign = flexmod.FlexDesign
fit_probit = flexmod.fit_probit

warnings.filterwarnings("ignore")

SEEDS = [42] + list(range(1, 20))
N_LOANS = 43000
REGIMES = ("high", "low")
MODELS = ["probit", "flex_probit", "rf", "xgb"]
OUT = ec.OUT


def fit_models(Xtr, ytr, Xte, spline_df, rf_leaf, xgb_par, seed):
    out = {}
    out["probit"] = fit_probit(Xtr, ytr, Xte, "probit")[0]
    fd = FlexDesign(spline_df).fit(Xtr)
    out["flex_probit"] = fit_probit(fd.transform(Xtr), ytr, fd.transform(Xte), "probit")[0]
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=rf_leaf,
                                max_features="sqrt", class_weight="balanced",
                                n_jobs=-1, random_state=seed).fit(Xtr, ytr)
    out["rf"] = rf.predict_proba(Xte)[:, 1]
    spw = (ytr == 0).sum() / (ytr == 1).sum()
    xg = XGBClassifier(**xgb_par, subsample=0.8, colsample_bytree=0.8,
                       scale_pos_weight=spw, eval_metric="auc",
                       n_jobs=-1, random_state=seed).fit(Xtr, ytr)
    out["xgb"] = xg.predict_proba(Xte)[:, 1]
    return out


def main():
    logf = open(OUT / "phase1fs_run.log", "w")

    def log(s=""):
        print(s, flush=True)
        logf.write(str(s) + "\n")
        logf.flush()

    ec.write_env("phase1fs_env.json")
    log("--- rebuild and verify against frozen split ---")
    X, y, meta = ec.build_frame()
    ec.verify_against_frozen(X, y, meta)

    with open(OUT / "phase1f_picks.json") as f:
        picks = json.load(f)
    log("\nhyperparameters held at the fair-design retuned picks:")
    for k, v in picks.items():
        log(f"  {k}: {v}")

    rows, setup = [], []
    for seed in SEEDS:
        X_tr, X_te, y_tr, y_te = ec.split(X, y, meta, seed=seed)
        pools_tr, pools_te = {}, {}
        for r in REGIMES:
            m = (meta.loc[X_tr.index, "regime"] == r).values
            pools_tr[r] = (ec.common_spec(X_tr[m].drop(columns="high_rate")), y_tr[m])
            m = (meta.loc[X_te.index, "regime"] == r).values
            pools_te[r] = (ec.common_spec(X_te[m].drop(columns="high_rate")), y_te[m])

        d_hi = int(pools_tr["high"][1].sum())
        low_rate = float(pools_tr["low"][1].mean())
        d_lo = int(round(N_LOANS * low_rate))
        te_loans = len(pools_te["high"][1])
        te_def = int(pools_te["high"][1].sum())

        designs = {"F-high": d_hi, "F-low": d_lo}
        setup.append({"seed": seed, "F_high_defaults": d_hi, "F_low_defaults": d_lo,
                      "n_loans": N_LOANS, "test_loans_matched": te_loans,
                      "test_defaults_matched": te_def,
                      "high_test_loans": len(pools_te["high"][1]),
                      "low_test_loans": len(pools_te["low"][1])})

        for design, n_def in designs.items():
            for r in REGIMES:
                Xp, yp = pools_tr[r]
                Xtr, ytr = ec.matched_subset(Xp, yp, N_LOANS, n_def, seed=seed)
                assert len(ytr) == N_LOANS and int(ytr.sum()) == n_def
                Xq, yq = pools_te[r]
                assert not set(Xtr.index) & set(Xq.index), "train/test overlap"
                pk = picks[f"{design}|{r}"]
                p = fit_models(Xtr, ytr, Xq, int(pk["spline_df"]), int(pk["rf_leaf"]),
                               {k: (int(v) if k != "learning_rate" else float(v))
                                for k, v in pk["xgb"].items()}, seed)
                pos = ec.matched_draw(yq, te_loans, te_def, seed=1000 + seed)
                yq_a = np.asarray(yq)
                for m in MODELS:
                    rows.append({"seed": seed, "design": design, "regime": r, "model": m,
                                 "test": "full", "auc": ec.auc_rank(yq_a, p[m])})
                    rows.append({"seed": seed, "design": design, "regime": r, "model": m,
                                 "test": "matched", "auc": ec.auc_rank(yq_a[pos], p[m][pos])})
        log(f"  seed {seed} done (F-high {d_hi} def, F-low {d_lo} def)")

    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "phase1fs_auc_by_seed.csv", index=False)
    pd.DataFrame(setup).to_csv(OUT / "phase1fs_setup.csv", index=False)

    piv = tab.set_index(["seed", "design", "regime", "model", "test"])["auc"]
    erows = []
    for design in ["F-high", "F-low"]:
        for test in ["full", "matched"]:
            for ml in ["rf", "xgb"]:
                for bm in ["probit", "flex_probit"]:
                    e = {}
                    for r in REGIMES:
                        v = np.array([piv[(s, design, r, ml, test)]
                                      - piv[(s, design, r, bm, test)] for s in SEEDS])
                        e[r] = v
                        erows.append({"design": design, "test": test, "ml": ml,
                                      "benchmark": bm, "contrast": r, "mean": v.mean(),
                                      "sd": v.std(ddof=1), "min": v.min(), "max": v.max(),
                                      "n_pos": int((v > 0).sum()), "n": len(SEEDS)})
                    d = e["high"] - e["low"]
                    erows.append({"design": design, "test": test, "ml": ml,
                                  "benchmark": bm, "contrast": "high-low", "mean": d.mean(),
                                  "sd": d.std(ddof=1), "min": d.min(), "max": d.max(),
                                  "n_pos": int((d > 0).sum()), "n": len(SEEDS)})
    et = pd.DataFrame(erows)
    et.to_csv(OUT / "phase1fs_edges.csv", index=False)

    log(f"\n{'=' * 86}\nEDGES: fair matched design over {len(SEEDS)} split seeds")
    for design in ["F-high", "F-low"]:
        for test in ["full", "matched"]:
            log(f"\n{design} / {test} test")
            for ml in ["rf", "xgb"]:
                for bm in ["probit", "flex_probit"]:
                    t = et[(et.design == design) & (et.test == test) & (et.ml == ml)
                           & (et.benchmark == bm)]
                    for _, row in t.iterrows():
                        log(f"  {ml.upper():4s}-{bm:12s} {row.contrast:9s} "
                            f"mean {row['mean']:+.4f}  sd {row['sd']:.4f}  "
                            f"min {row['min']:+.4f}  max {row['max']:+.4f}  "
                            f"{row.n_pos}/{row.n} > 0")

    log(f"\n{'=' * 86}\nmean AUC")
    log(tab.groupby(["design", "test", "regime", "model"])["auc"]
        .agg(["mean", "std", "min", "max"]).round(4).to_string())

    log(f"\n{'=' * 86}\nside by side, RF-Probit high-low")
    log("  paper, seed 42, unmatched                 +0.0095 [-0.0004, +0.0207]")
    log("  phase 2, 20 seeds, unmatched              mean +0.0071  (18/20 > 0)")
    log("  phase 1F, seed 42, matched, 10 draws      +0.0120  (10/10 > 0)")
    for design in ["F-high", "F-low"]:
        row = et[(et.design == design) & (et.test == "matched") & (et.ml == "rf")
                 & (et.benchmark == "probit") & (et.contrast == "high-low")].iloc[0]
        log(f"  this script, 20 seeds, {design:7s} matched   mean {row['mean']:+.4f}  "
            f"({row.n_pos}/{row.n} > 0)")
    log("\nwrote ext/output/phase1fs_*")
    logf.close()


if __name__ == "__main__":
    main()
