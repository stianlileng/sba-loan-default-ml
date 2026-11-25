"""Phase 4: does the edge survive a harder split than random 70/30?

Two splits, each inside each regime:
  time   - earliest 70% of loans by approval date train, latest 30% test
  lender - GroupShuffleSplit 70/30 on lender id, so no lender is in both sides

Two matching schemes, so the split change is not confounded with the matching:
  loans  - the paper's: low train size-matched to high train on loan count
  events - the fair one: both regimes matched on loans AND defaults

Models: base Probit, flexible Probit, RF, XGB. Hyperparameters are the paper's
frozen tuned values, so the only thing changing versus the paper is the split.

CIs: iid bootstrap for the time split, lender-clustered bootstrap for the lender
split (resample lenders with replacement, pool their loans).

Writes ext/output/phase4_*.csv.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ext_common as ec
from importlib import import_module

flexmod = import_module("21_flex_benchmarks")
FlexDesign = flexmod.FlexDesign
fit_probit = flexmod.fit_probit

warnings.filterwarnings("ignore")

B = 1000
SEED = 42
REGIMES = ("high", "low")
MODELS = ["probit", "flex_probit", "rf", "xgb"]
OUT = ec.OUT


def lender_id(meta):
    """bankfdicnumber, else NAME:bankname, else UNKNOWN."""
    fd = meta["bankfdicnumber"]
    s = fd.astype("string").str.strip()
    ok = s.notna() & (s != "") & (s.str.lower() != "nan")
    # FDIC numbers arrive as floats sometimes; normalise 12345.0 -> 12345
    s = s.str.replace(r"\.0$", "", regex=True)
    nm = meta["bankname"].astype("string").str.strip().str.upper()
    out = pd.Series("UNKNOWN", index=meta.index, dtype="object")
    out[ok] = "FDIC:" + s[ok]
    use_nm = (~ok) & nm.notna() & (nm != "")
    out[use_nm] = "NAME:" + nm[use_nm]
    return out


def time_split(idx, meta, frac=0.70):
    """Earliest frac by approval date to train. Stable, ties by row order."""
    d = meta.loc[idx, "approvaldate"]
    order = pd.DataFrame({"d": pd.to_datetime(d), "i": np.arange(len(idx))}) \
        .sort_values(["d", "i"], kind="stable").index
    k = int(round(frac * len(order)))
    return order[:k], order[k:]


def fit_models(Xtr, ytr, Xte, spline_df, rf_leaf, xgb_par):
    out, diag = {}, {}
    p, g = fit_probit(Xtr, ytr, Xte, "probit")
    out["probit"], diag["probit"] = p, g
    fd = FlexDesign(spline_df).fit(Xtr)
    p, g = fit_probit(fd.transform(Xtr), ytr, fd.transform(Xte), "probit")
    out["flex_probit"], diag["flex_probit"] = p, g
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=rf_leaf,
                                max_features="sqrt", class_weight="balanced",
                                n_jobs=-1, random_state=SEED).fit(Xtr, ytr)
    out["rf"] = rf.predict_proba(Xte)[:, 1]
    spw = (ytr == 0).sum() / (ytr == 1).sum()
    xg = XGBClassifier(**xgb_par, subsample=0.8, colsample_bytree=0.8,
                       scale_pos_weight=spw, eval_metric="auc",
                       n_jobs=-1, random_state=SEED).fit(Xtr, ytr)
    out["xgb"] = xg.predict_proba(Xte)[:, 1]
    return out, diag


def iid_boot(y, preds, B=B, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    acc = {m: np.empty(B) for m in preds}
    for b in range(B):
        ib = rng.integers(0, n, n)
        yb = y[ib]
        if yb.sum() == 0 or yb.sum() == len(yb):
            for m in preds:
                acc[m][b] = np.nan
            continue
        for m in preds:
            acc[m][b] = ec.auc_rank(yb, preds[m][ib])
    return acc, 0


def cluster_boot(y, preds, groups, B=B, seed=SEED):
    """Resample lenders with replacement, pool their loans."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    acc = {m: np.empty(B) for m in preds}
    dropped, ns = 0, []
    for b in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        ib = np.concatenate([members[g] for g in pick])
        yb = y[ib]
        ns.append(len(ib))
        if yb.sum() == 0 or yb.sum() == len(yb):
            dropped += 1
            for m in preds:
                acc[m][b] = np.nan
            continue
        for m in preds:
            acc[m][b] = ec.auc_rank(yb, preds[m][ib])
    return acc, dropped, int(np.median(ns))


def main():
    logf = open(OUT / "phase4_run.log", "w")

    def log(s=""):
        print(s, flush=True)
        logf.write(str(s) + "\n")
        logf.flush()

    ec.write_env("phase4_env.json")
    log("--- rebuild and verify against frozen split ---")
    X, y, meta = ec.build_frame()
    ec.verify_against_frozen(X, y, meta)

    rf_leaf, xgb_par = ec.tuned_params()
    with open(OUT / "phase1_picks.json") as f:
        spline_df = {k: int(v) for k, v in json.load(f)["spline_df"].items()}
    log(f"frozen hyperparameters: rf_leaf {rf_leaf} | xgb {xgb_par} | spline_df {spline_df}")

    meta = meta.copy()
    meta["lender"] = lender_id(meta)
    log(f"\nlender ids: {meta['lender'].nunique():,} distinct | "
        f"UNKNOWN on {int((meta['lender'] == 'UNKNOWN').sum()):,} loans "
        f"({100 * (meta['lender'] == 'UNKNOWN').mean():.3f}%)")

    # regime-level pools from the FULL model sample (the split replaces the paper's)
    pools = {}
    for r in REGIMES:
        m = (meta["regime"] == r).values
        pools[r] = (ec.common_spec(X[m].drop(columns="high_rate")), y[m], meta[m])
        log(f"  {r:4s} regime: {int(m.sum()):,} loans, {int(y[m].sum()):,} defaults")

    auc_rows, edge_rows, split_rows, diag_rows = [], [], [], []

    for split_kind in ["time", "lender"]:
        log(f"\n{'=' * 78}\nSPLIT: {split_kind}")
        raw = {}
        for r in REGIMES:
            Xr, yr, mr = pools[r]
            if split_kind == "time":
                tr_i, te_i = time_split(Xr.index, mr)
                d = pd.to_datetime(mr.loc[tr_i, "approvaldate"])
                d2 = pd.to_datetime(mr.loc[te_i, "approvaldate"])
                split_rows.append({"split": split_kind, "regime": r,
                                   "train_loans": len(tr_i), "test_loans": len(te_i),
                                   "train_defaults": int(yr.loc[tr_i].sum()),
                                   "test_defaults": int(yr.loc[te_i].sum()),
                                   "train_from": str(d.min().date()), "train_to": str(d.max().date()),
                                   "test_from": str(d2.min().date()), "test_to": str(d2.max().date())})
                log(f"  {r:4s} train {d.min().date()} to {d.max().date()} "
                    f"({len(tr_i):,} loans, {int(yr.loc[tr_i].sum()):,} def) | "
                    f"test {d2.min().date()} to {d2.max().date()} "
                    f"({len(te_i):,} loans, {int(yr.loc[te_i].sum()):,} def)")
            else:
                gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
                a, b_ = next(gss.split(Xr, yr, groups=mr["lender"].values))
                tr_i, te_i = Xr.index[a], Xr.index[b_]
                nl_tr = mr.loc[tr_i, "lender"].nunique()
                nl_te = mr.loc[te_i, "lender"].nunique()
                overlap = set(mr.loc[tr_i, "lender"]) & set(mr.loc[te_i, "lender"])
                assert not overlap, f"{r}: {len(overlap)} lenders on both sides"
                split_rows.append({"split": split_kind, "regime": r,
                                   "train_loans": len(tr_i), "test_loans": len(te_i),
                                   "train_defaults": int(yr.loc[tr_i].sum()),
                                   "test_defaults": int(yr.loc[te_i].sum()),
                                   "train_lenders": nl_tr, "test_lenders": nl_te,
                                   "test_loan_share": round(len(te_i) / len(Xr), 4)})
                log(f"  {r:4s} train {len(tr_i):,} loans / {nl_tr:,} lenders "
                    f"({int(yr.loc[tr_i].sum()):,} def) | test {len(te_i):,} loans / "
                    f"{nl_te:,} lenders ({int(yr.loc[te_i].sum()):,} def) | "
                    f"test share {len(te_i) / len(Xr):.3f}")
            raw[r] = (tr_i, te_i)

        n_hi_tr = len(raw["high"][0])
        d_hi_tr = int(pools["high"][1].loc[raw["high"][0]].sum())

        for matching in ["loans", "events"]:
            log(f"\n  matching = {matching}")
            preds, ys, grps = {}, {}, {}
            for r in REGIMES:
                Xr, yr, mr = pools[r]
                tr_i, te_i = raw[r]
                Xtr_all, ytr_all = Xr.loc[tr_i], yr.loc[tr_i]

                if r == "high":
                    Xtr, ytr = Xtr_all, ytr_all
                elif matching == "loans":
                    Xtr, _, ytr, _ = train_test_split(
                        Xtr_all, ytr_all, train_size=min(n_hi_tr, len(ytr_all) - 1),
                        stratify=ytr_all, random_state=SEED)
                else:
                    n_def = min(d_hi_tr, int(ytr_all.sum()))
                    n_loan = min(n_hi_tr, len(ytr_all))
                    avail0 = int((ytr_all == 0).sum())
                    n_loan = min(n_loan, n_def + avail0)
                    Xtr, ytr = ec.matched_subset(Xtr_all, ytr_all, n_loan, n_def, seed=SEED)

                Xte, yte = Xr.loc[te_i], yr.loc[te_i]
                assert not set(Xtr.index) & set(Xte.index), "train/test overlap"
                p, diag = fit_models(Xtr, ytr, Xte, spline_df[r], rf_leaf[r], xgb_par[r])
                for m, g in diag.items():
                    diag_rows.append({"split": split_kind, "matching": matching,
                                      "regime": r, "model": m, **g})
                preds[r] = p
                ys[r] = np.asarray(yte)
                grps[r] = mr.loc[te_i, "lender"].to_numpy()
                log(f"    {r:4s} train {len(ytr):,} loans / {int(ytr.sum()):,} def "
                    f"(rate {ytr.mean():.4%}) -> test AUC " +
                    " ".join(f"{m} {ec.auc_rank(yte, p[m]):.4f}" for m in MODELS))
                for m in MODELS:
                    auc_rows.append({"split": split_kind, "matching": matching, "regime": r,
                                     "model": m, "auc": ec.auc_rank(yte, p[m]),
                                     "n_train": len(ytr), "def_train": int(ytr.sum()),
                                     "n_test": len(yte), "def_test": int(yte.sum())})

            # ---- CIs ----
            draws, info = {}, {}
            for r in REGIMES:
                if split_kind == "lender":
                    acc, dropped, med = cluster_boot(ys[r], preds[r], grps[r])
                    info[r] = {"dropped": dropped, "median_n": med}
                else:
                    acc, dropped = iid_boot(ys[r], preds[r])
                    info[r] = {"dropped": dropped, "median_n": len(ys[r])}
                draws[r] = acc

            for ml in ["rf", "xgb"]:
                for bm in ["probit", "flex_probit"]:
                    e = {}
                    for r in REGIMES:
                        pt = ec.auc_rank(ys[r], preds[r][ml]) - ec.auc_rank(ys[r], preds[r][bm])
                        arr = draws[r][ml] - draws[r][bm]
                        arr = arr[~np.isnan(arr)]
                        e[r] = arr
                        lo, hi = ec.pct_ci(arr)
                        edge_rows.append({"split": split_kind, "matching": matching,
                                          "ml": ml, "benchmark": bm, "contrast": r,
                                          "edge": pt, "ci_lo": lo, "ci_hi": hi,
                                          "share_le_0": float((arr <= 0).mean()),
                                          "boot_dropped": info[r]["dropped"],
                                          "boot_median_n": info[r]["median_n"]})
                    k = min(len(e["high"]), len(e["low"]))
                    d = e["high"][:k] - e["low"][:k]
                    lo, hi = ec.pct_ci(d)
                    pt = ((ec.auc_rank(ys["high"], preds["high"][ml])
                           - ec.auc_rank(ys["high"], preds["high"][bm]))
                          - (ec.auc_rank(ys["low"], preds["low"][ml])
                             - ec.auc_rank(ys["low"], preds["low"][bm])))
                    edge_rows.append({"split": split_kind, "matching": matching,
                                      "ml": ml, "benchmark": bm, "contrast": "high-low",
                                      "edge": pt, "ci_lo": lo, "ci_hi": hi,
                                      "share_le_0": float((d <= 0).mean()),
                                      "boot_dropped": np.nan, "boot_median_n": np.nan})

    pd.DataFrame(split_rows).to_csv(OUT / "phase4_splits.csv", index=False)
    pd.DataFrame(auc_rows).to_csv(OUT / "phase4_auc.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(OUT / "phase4_fit_diagnostics.csv", index=False)
    et = pd.DataFrame(edge_rows)
    et.to_csv(OUT / "phase4_edges.csv", index=False)

    log(f"\n{'=' * 78}\nEDGES by split and matching")
    for sk in ["time", "lender"]:
        for mt in ["loans", "events"]:
            log(f"\n{sk} split / {mt} matching")
            for ml in ["rf", "xgb"]:
                for bm in ["probit", "flex_probit"]:
                    t = et[(et.split == sk) & (et.matching == mt) & (et.ml == ml)
                           & (et.benchmark == bm)]
                    s = "  ".join(f"{row.contrast} {row.edge:+.4f} "
                                  f"[{row.ci_lo:+.4f}, {row.ci_hi:+.4f}]"
                                  for _, row in t.iterrows())
                    log(f"  {ml.upper():4s}-{bm:12s} {s}")
    log("\npaper random split, for reference: RF-Probit high +0.0195, low +0.0101, "
        "high-low +0.0095")
    log("\nwrote ext/output/phase4_*")
    logf.close()


if __name__ == "__main__":
    main()
