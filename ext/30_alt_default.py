"""Phase 7f: does the edge depend on the 36-month default definition?

Charge-off timing is administrative and lagged, so the 36-month cut is a choice.
This recomputes the outcome at 12, 24 and 36 months and refits.

Two things are deliberately NOT done, and are reported rather than worked around:

  48-month window - infeasible for the high regime. Approvals run to Jun 2023
      and the data is as of 2026-06-30, so only loans approved by Jun 2022 have
      a full 48 months. Counts are printed so the restriction is visible.

  liquidation-inclusive outcome - impossible. LoanStatus in these files takes
      exactly three values (PIF, EXEMPT, CHGOFF). There is no
      in-default-but-not-charged-off code to add.

To isolate the outcome definition, the train and test ROWS are the paper's own
seed-42 sets and only the outcome is swapped. Hyperparameters stay frozen.

Writes ext/output/phase7f_*.csv.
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

WINDOWS = [12, 24, 36]
SEED = 42
B = 1000
ASOF = pd.Timestamp("2026-06-30")
REGIMES = ("high", "low")
MODELS = ["probit", "flex_probit", "rf", "xgb"]
OUT = ec.OUT


def outcome(meta, months):
    appr = pd.to_datetime(meta["approvaldate"])
    co = pd.to_datetime(meta["chargeoffdate"])
    m = (co - appr).dt.days / 30.44
    yv = (m.notna() & (m <= months)).astype(int)
    full = (appr + pd.DateOffset(months=months)) <= ASOF
    return yv, full


def fit_models(Xtr, ytr, Xte, spline_df, rf_leaf, xgb_par):
    out = {}
    out["probit"] = fit_probit(Xtr, ytr, Xte, "probit")[0]
    fd = FlexDesign(spline_df).fit(Xtr)
    out["flex_probit"] = fit_probit(fd.transform(Xtr), ytr, fd.transform(Xte), "probit")[0]
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=rf_leaf,
                                max_features="sqrt", class_weight="balanced",
                                n_jobs=-1, random_state=SEED).fit(Xtr, ytr)
    out["rf"] = rf.predict_proba(Xte)[:, 1]
    spw = (ytr == 0).sum() / (ytr == 1).sum()
    xg = XGBClassifier(**xgb_par, subsample=0.8, colsample_bytree=0.8,
                       scale_pos_weight=spw, eval_metric="auc",
                       n_jobs=-1, random_state=SEED).fit(Xtr, ytr)
    out["xgb"] = xg.predict_proba(Xte)[:, 1]
    return out


def main():
    logf = open(OUT / "phase7f_run.log", "w")

    def log(s=""):
        print(s, flush=True)
        logf.write(str(s) + "\n")
        logf.flush()

    ec.write_env("phase7f_env.json")
    log("--- rebuild and verify against frozen split ---")
    X, y, meta = ec.build_frame()
    X_train, X_test, y_train, y_test = ec.verify_against_frozen(X, y, meta)
    base_sets = ec.option_b_sets(X_train, y_train, X_test, y_test, meta)
    rf_leaf, xgb_par = ec.tuned_params()
    with open(OUT / "phase1_picks.json") as f:
        spline_df = {k: int(v) for k, v in json.load(f)["spline_df"].items()}

    # ---- 48-month feasibility, stated explicitly ----
    log(f"\n{'=' * 90}\n48-month window feasibility (why it is excluded)")
    for w in [36, 48]:
        _, full = outcome(meta, w)
        for r in REGIMES:
            m = (meta["regime"] == r).values
            log(f"  {w}-month: {r:4s} regime {int(full[m].sum()):>7,} of "
                f"{int(m.sum()):>7,} loans have a full window "
                f"({100 * full[m].mean():.1f}%)")
    log("  -> 48 months is unusable for the high regime, so windows are 12, 24, 36.")

    log(f"\n{'=' * 90}\nLoanStatus codes present (why no liquidation variant)")
    log(meta["loanstatus"].astype(str).str.strip().value_counts().to_string())

    # ---- outcome counts ----
    log(f"\n{'=' * 90}\ndefault counts by window (paper's rows)")
    crows = []
    outs = {}
    for w in WINDOWS:
        yv, full = outcome(meta, w)
        outs[w] = yv
        for r in REGIMES:
            for part, idx in [("train", base_sets[r][0].index), ("test", base_sets[r][2].index)]:
                crows.append({"window": w, "regime": r, "part": part,
                              "loans": len(idx), "defaults": int(yv.loc[idx].sum()),
                              "rate_pct": round(100 * yv.loc[idx].mean(), 3),
                              "full_window_pct": round(100 * full.loc[idx].mean(), 1)})
    ct = pd.DataFrame(crows)
    ct.to_csv(OUT / "phase7f_counts.csv", index=False)
    log(ct.to_string(index=False))
    chk = ct[(ct.window == 36) & (ct.part == "test")].set_index("regime")["defaults"]
    log(f"\n  check vs frozen: 36-month high test {chk['high']} (expect 484), "
        f"low test {chk['low']} (expect 1911)")
    assert chk["high"] == 484 and chk["low"] == 1911, "36-month outcome does not match frozen"

    # ---- refit per window ----
    arows, erows = [], []
    for w in WINDOWS:
        yv = outs[w]
        log(f"\n{'=' * 90}\nwindow = {w} months")
        preds, ys = {}, {}
        for r in REGIMES:
            Xtr, _, Xte, _ = base_sets[r]
            ytr, yte = yv.loc[Xtr.index], yv.loc[Xte.index]
            if ytr.sum() < 30 or yte.sum() < 30:
                log(f"  {r}: only {int(ytr.sum())} train / {int(yte.sum())} test "
                    f"defaults, skipping")
                continue
            p = fit_models(Xtr, ytr, Xte, spline_df[r], rf_leaf[r], xgb_par[r])
            preds[r], ys[r] = p, np.asarray(yte)
            for m in MODELS:
                a = ec.auc_rank(yte, p[m])
                arows.append({"window": w, "regime": r, "model": m, "auc": a,
                              "def_train": int(ytr.sum()), "def_test": int(yte.sum())})
            log(f"  {r}: {int(ytr.sum()):>5,} train def / {int(yte.sum()):>5,} test def | "
                + " ".join(f"{m} {ec.auc_rank(yte, p[m]):.4f}" for m in MODELS))

        if set(preds) != set(REGIMES):
            continue
        idx = ec.boot_indices({r: len(ys[r]) for r in REGIMES}, B=B, seed=SEED, order=REGIMES)
        draws = {}
        for r in REGIMES:
            a = {m: np.empty(B) for m in MODELS}
            for b in range(B):
                ib = idx[r][b]
                yb = ys[r][ib]
                for m in MODELS:
                    a[m][b] = ec.auc_rank(yb, preds[r][m][ib])
            draws[r] = a
        for ml in ["rf", "xgb"]:
            for bm in ["probit", "flex_probit"]:
                e = {}
                for r in REGIMES:
                    pt = ec.auc_rank(ys[r], preds[r][ml]) - ec.auc_rank(ys[r], preds[r][bm])
                    arr = draws[r][ml] - draws[r][bm]
                    e[r] = arr
                    lo, hi = ec.pct_ci(arr)
                    erows.append({"window": w, "ml": ml, "benchmark": bm, "contrast": r,
                                  "edge": pt, "ci_lo": lo, "ci_hi": hi,
                                  "share_le_0": float((arr <= 0).mean())})
                d = e["high"] - e["low"]
                pt = ((ec.auc_rank(ys["high"], preds["high"][ml])
                       - ec.auc_rank(ys["high"], preds["high"][bm]))
                      - (ec.auc_rank(ys["low"], preds["low"][ml])
                         - ec.auc_rank(ys["low"], preds["low"][bm])))
                lo, hi = ec.pct_ci(d)
                erows.append({"window": w, "ml": ml, "benchmark": bm, "contrast": "high-low",
                              "edge": pt, "ci_lo": lo, "ci_hi": hi,
                              "share_le_0": float((d <= 0).mean())})

    pd.DataFrame(arows).to_csv(OUT / "phase7f_auc.csv", index=False)
    et = pd.DataFrame(erows)
    et.to_csv(OUT / "phase7f_edges.csv", index=False)

    log(f"\n{'=' * 90}\nEDGES by default window")
    for w in WINDOWS:
        t = et[et.window == w]
        if t.empty:
            continue
        log(f"\n  {w} months")
        for ml in ["rf", "xgb"]:
            for bm in ["probit", "flex_probit"]:
                s = t[(t.ml == ml) & (t.benchmark == bm)]
                line = "  ".join(f"{row.contrast} {row.edge:+.4f} "
                                 f"[{row.ci_lo:+.4f}, {row.ci_hi:+.4f}]"
                                 for _, row in s.iterrows())
                log(f"    {ml.upper():4s}-{bm:12s} {line}")
    log("\nwrote ext/output/phase7f_*")
    logf.close()


if __name__ == "__main__":
    main()
