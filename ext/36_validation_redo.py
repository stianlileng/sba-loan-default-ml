"""Phase 4R: the retune promise, and a stratified repeated lender split.
(PREREG addendum 6)

Part A closes a pre-registration violation. PREREG section 4 promised a
secondary arm "retuned by CV on each new training set" and only the primary
frozen-parameter arm ran. The frozen values were tuned on the paper's random
70%, which overlaps most of the time split's own test rows.

Part B separates two mechanisms phase 4 conflated. Its lender split used
GroupShuffleSplit, exactly as pre-registered, which keeps lenders disjoint but
does NOT balance the outcome: the high regime trained at 3.09% default and
tested at 1.58%. So the 0.09 AUC collapse could be lender novelty or a
population shift. StratifiedGroupKFold over 10 draws holds lenders disjoint
AND balances the outcome, which tells the two apart.

Phase 4 is not replaced. Its result stays the pre-specified primary; this sits
beside it.
"""
import json
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import (GroupShuffleSplit, StratifiedGroupKFold,
                                     StratifiedKFold, train_test_split)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ext_common as ec  # noqa: E402

val = import_module("25_validation")
lender_id = val.lender_id
time_split = val.time_split
fit_models = val.fit_models
cluster_boot = val.cluster_boot

OUT = ec.OUT
SEED = 42
REGIMES = ("high", "low")
DRAW_SEEDS = [42, 1, 2, 3]                      # x 3 folds each = 12 draws
# Why folds as well as seeds: taking only fold 0 of each of 10 seeds gives test
# sets that overlap at a mean pairwise Jaccard of 0.674, because the splitter
# assigns lenders greedily and `shuffle` barely moves the partition. Using all
# three folds of four seeds restores the spread to 0.209, against a 0.20
# reference for independent one-third samples. PREREG deviation note 3.

RF_LEAF_GRID = [50, 100, 200]
XGB_GRID = [dict(max_depth=2, n_estimators=n, learning_rate=lr)
            for n in (200, 400, 800) for lr in (0.03, 0.1)]
DF_GRID = [3, 4, 5, 6]
MODELS = ("probit", "flex_probit", "rf", "xgb")
PAIRS = (("rf", "probit"), ("rf", "flex_probit"),
         ("xgb", "probit"), ("xgb", "flex_probit"))

LOG = []


def log(msg=""):
    print(msg, flush=True)
    LOG.append(str(msg))


# ------------------------------------------------------------------ tuning
def cv_score(X, y, kind, value):
    """5-fold CV AUC on training rows only. kind in {rf, xgb, df}."""
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    s = []
    for a, b in cv.split(X, y):
        Xa, ya, Xb, yb = X.iloc[a], y.iloc[a], X.iloc[b], y.iloc[b]
        assert not set(Xa.index) & set(Xb.index), "CV fold overlap"
        if kind == "rf":
            p, _ = fit_models(Xa, ya, Xb, 3, value, XGB_GRID[0])
            p = p["rf"]
        elif kind == "xgb":
            p, _ = fit_models(Xa, ya, Xb, 3, 200, value)
            p = p["xgb"]
        else:
            p, _ = fit_models(Xa, ya, Xb, value, 200, XGB_GRID[0])
            p = p["flex_probit"]
        s.append(ec.auc_rank(yb, p))
    return float(np.mean(s)), float(np.std(s, ddof=1))


def one_se(rows, simpler):
    best = max(r["cv_auc"] for r in rows)
    sd = [r["sd"] for r in rows if r["cv_auc"] == best][0]
    ok = [r for r in rows if r["cv_auc"] >= best - sd]
    return sorted(ok, key=simpler)[0]


def retune(X, y, tag, trows):
    """Part A: retune on this split's own training set."""
    t0 = time.time()
    rows = [dict(tag=tag, what="rf_leaf", value=v,
                 **dict(zip(("cv_auc", "sd"), cv_score(X, y, "rf", v))))
            for v in RF_LEAF_GRID]
    rf_leaf = int(one_se(rows, lambda r: -r["value"])["value"])
    trows += rows

    rows = [dict(tag=tag, what="xgb", value=json.dumps(v),
                 **dict(zip(("cv_auc", "sd"), cv_score(X, y, "xgb", v))))
            for v in XGB_GRID]
    pick = one_se(rows, lambda r: (json.loads(r["value"])["n_estimators"],
                                   json.loads(r["value"])["learning_rate"]))
    xgb_par = json.loads(pick["value"])
    trows += rows

    rows = [dict(tag=tag, what="spline_df", value=v,
                 **dict(zip(("cv_auc", "sd"), cv_score(X, y, "df", v))))
            for v in DF_GRID]
    df = int(one_se(rows, lambda r: r["value"])["value"])
    trows += rows

    log(f"    {tag}: rf_leaf {rf_leaf} | xgb {xgb_par} | spline_df {df} "
        f"({time.time()-t0:.0f}s)")
    return rf_leaf, xgb_par, df


def match_loans(Xtr_all, ytr_all, regime, n_hi_tr):
    """Phase 4's "loans" matching, replicated exactly (25_validation.py:213).

    Phase 4 size-matches the low training set to the high one, so that the
    high-versus-low comparison is not confounded by the low regime having six
    times the training rows. Phase 4R has to do the same, or its frozen arm is
    not phase 4's number and the frozen-versus-retuned contrast would be
    measuring two changes at once.
    """
    if regime == "high":
        return Xtr_all, ytr_all
    Xtr, _, ytr, _ = train_test_split(
        Xtr_all, ytr_all, train_size=min(n_hi_tr, len(ytr_all) - 1),
        stratify=ytr_all, random_state=SEED)
    return Xtr, ytr


def score(yte, preds, tag_fields, arows, erows):
    for m in MODELS:
        arows.append({**tag_fields, "model": m,
                      "auc": ec.auc_checked(yte, preds[m]),
                      "n_test": len(yte), "def_test": int(yte.sum())})
    a = {r["model"]: r["auc"] for r in arows[-len(MODELS):]}
    for ml, bm in PAIRS:
        erows.append({**tag_fields, "ml": ml, "benchmark": bm,
                      "edge": a[ml] - a[bm]})
    return a


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    ec.write_env("phase4r_env.json")
    log("--- phase 4R: retune promise + stratified repeated lender split ---")

    X, y, meta = ec.build_frame()
    ec.verify_against_frozen(X, y, meta)
    rf_leaf_frozen, xgb_par_frozen = ec.tuned_params()
    with open(OUT / "phase1_picks.json") as f:
        df_frozen = {k: int(v) for k, v in json.load(f)["spline_df"].items()}
    log(f"frozen: rf_leaf {rf_leaf_frozen} | xgb {xgb_par_frozen} | "
        f"spline_df {df_frozen}")

    meta = meta.copy()
    meta["lender"] = lender_id(meta)
    pools = {}
    for r in REGIMES:
        m = (meta["regime"] == r).values
        pools[r] = (ec.common_spec(X[m].drop(columns="high_rate")), y[m], meta[m])
        log(f"  {r:4s} pool {int(m.sum()):,} loans, {int(y[m].sum()):,} defaults, "
            f"{pools[r][2]['lender'].nunique():,} lenders")

    arows, erows, srows, trows, picks = [], [], [], [], {}

    # phase 4's own AUCs, to assert the frozen arm reproduces them
    p4 = pd.read_csv(OUT / "phase4_auc.csv")
    p4 = p4[p4["matching"] == "loans"].set_index(["split", "regime", "model"])["auc"]

    # ---------------- Part A: the pre-registered secondary retune ----------
    log("\n=== Part A: retuned on each split's own training set ===")
    log("size-matched to the high training set, exactly as phase 4 does, so the")
    log("hyperparameters are the only thing that changes versus phase 4")
    for split_kind in ("time", "lender"):
        # split both regimes first, so the high train size is known for matching
        raw = {}
        for r in REGIMES:
            Xr, yr, mr = pools[r]
            if split_kind == "time":
                raw[r] = time_split(Xr.index, mr)
            else:
                gss = GroupShuffleSplit(n_splits=1, test_size=0.30,
                                        random_state=SEED)
                a, b = next(gss.split(Xr, yr, groups=mr["lender"].values))
                raw[r] = (Xr.index[a], Xr.index[b])
                assert not (set(mr.loc[raw[r][0], "lender"])
                            & set(mr.loc[raw[r][1], "lender"])), "lender overlap"
        n_hi_tr = len(raw["high"][0])

        for r in REGIMES:
            Xr, yr, mr = pools[r]
            tr_i, te_i = raw[r]
            Xtr, ytr = match_loans(Xr.loc[tr_i], yr.loc[tr_i], r, n_hi_tr)
            Xte, yte = Xr.loc[te_i], yr.loc[te_i]
            assert not set(Xtr.index) & set(Xte.index), "train/test overlap"
            log(f"  retuning {split_kind}/{r} on {len(ytr):,} training loans "
                f"({int(ytr.sum()):,} defaults) after matching")
            picks[(split_kind, r)] = retune(Xtr, ytr, f"{split_kind}/{r}", trows)
            pd.DataFrame(trows).to_csv(OUT / "phase4r_tuning.csv", index=False)

            rl, xp, dfv = picks[(split_kind, r)]
            for arm, (L, P, D) in (("frozen", (rf_leaf_frozen[r], xgb_par_frozen[r],
                                               df_frozen[r])),
                                   ("retuned", (rl, xp, dfv))):
                preds, _ = fit_models(Xtr, ytr, Xte, D, L, P)
                a = score(yte, preds,
                          {"part": "A", "split": split_kind, "regime": r,
                           "arm": arm, "draw": SEED}, arows, erows)
                log(f"    {arm:8s} " + "  ".join(f"{m} {a[m]:.4f}" for m in MODELS))
                if arm == "frozen":
                    bad = []
                    for m in MODELS:
                        want = float(p4.loc[(split_kind, r, m)])
                        if abs(a[m] - want) > 1e-6:
                            bad.append((m, a[m], want))
                    if bad:
                        raise AssertionError(
                            f"{split_kind}/{r} frozen arm does not reproduce "
                            f"phase 4: {bad}")
                    log(f"             reproduces phase 4 exactly")

    pd.DataFrame(arows).to_csv(OUT / "phase4r_auc.csv", index=False)
    pd.DataFrame(erows).to_csv(OUT / "phase4r_edges.csv", index=False)

    # ---------------- Part B: stratified, repeated lender split ------------
    log(f"\n=== Part B: StratifiedGroupKFold lender split, "
        f"{3 * len(DRAW_SEEDS)} draws, frozen hyperparameters ===")
    log("low training sets size-matched to the high draw of the same label, as in")
    log("phase 4 and Part A, so stratification is the only change versus phase 4")

    # build every draw for both regimes first, so the high train size for a
    # given draw label is known when the low side of that label is matched
    all_draws = {}
    for r in REGIMES:
        Xr, yr, mr = pools[r]
        d = {}
        for seed in DRAW_SEEDS:
            sgk = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
            for fold, (a_i, b_i) in enumerate(sgk.split(Xr, yr,
                                                        groups=mr["lender"].values)):
                d[f"{seed}.{fold}"] = (Xr.index[a_i], Xr.index[b_i])
        all_draws[r] = d
    labels = sorted(all_draws["high"], key=lambda s: (int(s.split(".")[0]),
                                                      int(s.split(".")[1])))

    for r in REGIMES:
        Xr, yr, mr = pools[r]
        for draw in labels:
            tr_i, te_i = all_draws[r][draw]
            l_tr = set(mr.loc[tr_i, "lender"])
            l_te = set(mr.loc[te_i, "lender"])
            assert not (l_tr & l_te), f"{r}/{draw}: lenders on both sides"

            n_hi = len(all_draws["high"][draw][0])
            Xtr, ytr = match_loans(Xr.loc[tr_i], yr.loc[tr_i], r, n_hi)
            Xte, yte = Xr.loc[te_i], yr.loc[te_i]
            assert not set(Xtr.index) & set(Xte.index), "train/test overlap"

            rate_tr = float(ytr.mean())
            rate_te = float(yte.mean())
            srows.append({"regime": r, "draw": draw,
                          "train_loans": len(ytr), "test_loans": len(yte),
                          "train_defaults": int(ytr.sum()),
                          "test_defaults": int(yte.sum()),
                          "train_rate": rate_tr, "test_rate": rate_te,
                          "rate_gap_pp": 100 * (rate_tr - rate_te),
                          "train_lenders": len(l_tr), "test_lenders": len(l_te)})

            preds, _ = fit_models(Xtr, ytr, Xte, df_frozen[r],
                                  rf_leaf_frozen[r], xgb_par_frozen[r])
            a = score(yte, preds,
                      {"part": "B", "split": "lender_strat", "regime": r,
                       "arm": "frozen", "draw": draw}, arows, erows)
            log(f"  {r:4s} draw {draw:>5s} | train {rate_tr:.3%} test {rate_te:.3%} "
                f"(gap {100*(rate_tr-rate_te):+.2f} pp) | "
                + "  ".join(f"{m} {a[m]:.4f}" for m in MODELS))

            if draw == "42.0":                  # clustered CIs on one draw only
                acc, dropped, med_n = cluster_boot(
                    np.asarray(yte, dtype=int), preds,
                    mr.loc[te_i, "lender"].values)
                log(f"       clustered bootstrap: {dropped} draws dropped, "
                    f"median resampled n {med_n:,}")
                for ml, bm in PAIRS:
                    # difference first, so pairing survives any dropped draws
                    d = np.asarray(acc[ml]) - np.asarray(acc[bm])
                    lo = float(np.nanpercentile(d, 2.5))
                    hi = float(np.nanpercentile(d, 97.5))
                    erows.append({"part": "B_ci", "split": "lender_strat",
                                  "regime": r, "arm": "frozen", "draw": draw,
                                  "ml": ml, "benchmark": bm,
                                  "edge": a[ml] - a[bm], "ci_lo": lo, "ci_hi": hi,
                                  "boot_dropped": dropped, "boot_median_n": med_n})
                    log(f"       {ml:4s} - {bm:12s} {a[ml]-a[bm]:+.4f} "
                        f"[{lo:+.4f}, {hi:+.4f}]")

            pd.DataFrame(srows).to_csv(OUT / "phase4r_splits.csv", index=False)
            pd.DataFrame(arows).to_csv(OUT / "phase4r_auc.csv", index=False)
            pd.DataFrame(erows).to_csv(OUT / "phase4r_edges.csv", index=False)

    # ---------------- decision rules, applied mechanically -----------------
    log("\n=== decision rules (PREREG addendum 6) ===")
    au = pd.DataFrame(arows)
    ed = pd.DataFrame(erows)
    B = ed[ed["part"] == "B"]
    auB = au[au["part"] == "B"]

    dec = []
    # D1: does "no measurable RF advantage under lender holdout" survive?
    g = B[(B.regime == "high") & (B.ml == "rf") & (B.benchmark == "flex_probit")]
    mean, npos = float(g.edge.mean()), int((g.edge > 0).sum())
    # PREREG D1, scaled to 12 draws by deviation note 3: survives if the mean
    # edge is below +0.005 and fewer than 10 of 12 draws are positive.
    d1_survives = bool(mean < 0.005 and npos < 10)
    log(f"  D1 RF-FlexProbit high over {len(g)} stratified draws: mean "
        f"{mean:+.4f}, sd {g.edge.std(ddof=1):.4f}, {npos}/{len(g)} positive "
        f"-> original reading {'SURVIVES' if d1_survives else 'WRONG'}")
    dec.append({"rule": "D1", "mean": mean, "sd": float(g.edge.std(ddof=1)),
                "n_pos": npos, "n": len(g), "verdict":
                "original reading survives" if d1_survives else "original reading wrong"})

    # D2: how much of the collapse was the base-rate gap?
    hi = auB[auB.regime == "high"].groupby("model")["auc"].mean()
    log(f"  D2 mean high-regime AUC across draws: "
        + ", ".join(f"{m} {hi[m]:.4f}" for m in MODELS))
    lo_all = float(hi.min())
    verdict = ("base-rate artifact, rewrite phase 4" if lo_all > 0.74
               else "lender novelty, caveat sound" if lo_all < 0.72
               else "both matter")
    log(f"     min across models {lo_all:.4f} -> {verdict}")
    dec.append({"rule": "D2", "min_high_auc": lo_all, "verdict": verdict,
                **{f"auc_{m}": float(hi[m]) for m in MODELS}})

    # D3: was one draw enough?
    sd_hi = float(auB[(auB.regime == "high") & (auB.model == "rf")]["auc"].std(ddof=1))
    log(f"  D3 across-draw SD of high-regime RF AUC: {sd_hi:.4f} -> "
        f"{'single draw NOT publishable' if sd_hi > 0.01 else 'single draw acceptable'}")
    dec.append({"rule": "D3", "sd_high_rf_auc": sd_hi,
                "verdict": "single draw not publishable" if sd_hi > 0.01
                           else "single draw acceptable"})

    # D4: frozen vs retuned
    A = ed[ed["part"] == "A"]
    w = A.pivot_table(index=["split", "regime", "ml", "benchmark"],
                      columns="arm", values="edge")
    w["gap"] = (w["retuned"] - w["frozen"]).abs()
    log(f"  D4 frozen vs retuned edges: max |gap| {w['gap'].max():.4f} "
        f"({int((w['gap'] > 0.005).sum())} of {len(w)} exceed 0.005)")
    for idx, row in w[w["gap"] > 0.005].iterrows():
        log(f"     {idx}: frozen {row['frozen']:+.4f} retuned {row['retuned']:+.4f}")
    dec.append({"rule": "D4", "max_gap": float(w["gap"].max()),
                "n_over_005": int((w["gap"] > 0.005).sum()), "n": len(w)})

    pd.DataFrame(dec).to_csv(OUT / "phase4r_decisions.csv", index=False)
    w.reset_index().to_csv(OUT / "phase4r_frozen_vs_retuned.csv", index=False)

    log(f"\nwrote ext/output/phase4r_*  ({time.time()-t0:.0f}s total)")
    (OUT / "phase4r_run.log").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
