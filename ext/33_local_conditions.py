"""Phase 5d: does local unemployment explain the region shift? (PREREG addendum 5)

The paper finds Census division gains SHAP importance in the high-rate regime
(+2.7 pp Probit, +6.3 RF, +5.2 XGB) and conjectures that the shift "may reflect
regional economic conditions, such as local unemployment, rather than anything
about the loans themselves", adding that loan-level data alone cannot test it.

With state unemployment merged in it can be tested. Two separate questions:
  (a) does local unemployment predict default at all?
  (b) does it absorb what `division` is doing, especially the extra work
      `division` does in the high regime?

Design is the paper's own (seed 42, option B size-matched low train), because
the target is the paper's own Figure 5 decomposition and it has to sit on the
same design to be comparable. A fair-matched secondary run checks the AUC side.

All primary UR features are observable at approval. One lookahead arm is run
and reported separately; it is never quoted as a predictive gain.
"""
import json
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ext_common as ec  # noqa: E402

flexmod = import_module("21_flex_benchmarks")
FlexDesign = flexmod.FlexDesign
fit_probit = flexmod.fit_probit
drop_degenerate = flexmod.drop_degenerate

OUT = ec.OUT
SEED = ec.SEED
FRED = HERE.parent / "data_ext" / "fred"

# pre-registered grids (addendum 5)
RF_LEAF_GRID = [50, 100, 200]
XGB_GRID = [dict(max_depth=2, n_estimators=n, learning_rate=lr)
            for n in (200, 400, 800) for lr in (0.03, 0.1)]
DF_GRID = [3, 4, 5, 6]

# `ur_imputed` was pre-registered as a fourth feature but is NOT used: it is
# bit-identical to the paper's existing `division_other` dummy, because the
# territories with no FRED series (PR, GU, VI, MP) are exactly that Census
# category. Including both makes the Probit design singular. The imputation is
# still flagged in the model, by the column that was already there.
UR_PRIMARY = ["ur_level", "ur_rel_med", "ur_chg_12m"]
UR_DROPPED = ["ur_imputed"]
UR_FWD = ["ur_chg_fwd36"]

# frozen values the base arm must reproduce (CLAUDE.md)
FROZEN_BASE = {("probit", "high"): 0.767, ("probit", "low"): 0.776,
               ("rf", "high"): 0.786, ("rf", "low"): 0.786}

LOG = []


def log(msg=""):
    print(msg, flush=True)
    LOG.append(str(msg))


# ---------------------------------------------------------------- FRED panel
def ur_panel():
    """Monthly state unemployment, wide -> long, with the derived features."""
    frames = []
    for f in sorted(FRED.glob("stateur_*.csv")):
        frames.append(pd.read_csv(f, parse_dates=["observation_date"])
                      .set_index("observation_date"))
    ur = pd.concat(frames, axis=1).sort_index()
    assert not ur.columns.duplicated().any(), "duplicate FRED series"
    ur.columns = [c[:-2] for c in ur.columns]          # ALUR -> AL
    assert ur.shape[1] == 51, f"expected 51 series, got {ur.shape[1]}"

    # 2025-10 is empty for all 51 states in the FRED download (a BLS gap).
    # It is outside every approval window, so no primary feature touches it,
    # but ur_chg_fwd36 for 2022-10 approvals reaches it. Interpolate that one
    # month linearly. Deviation from addendum 5, logged and reported.
    gaps = ur.index[ur.isna().all(axis=1)]
    if len(gaps):
        ur = ur.interpolate(method="time", limit_area="inside")
        log(f"  FRED gap interpolated for {[str(g.date()) for g in gaps]} "
            f"(affects the lookahead arm only)")
    assert ur.notna().all().all(), "FRED still has holes after interpolation"

    med = ur.median(axis=1)                             # cross-state median, by month

    def melt(df, name):
        out = df.reset_index().melt(id_vars="observation_date", var_name="state",
                                    value_name=name)
        return out.rename(columns={"observation_date": "ym"})

    # shift on the monthly index, then melt, so every state lines up by month
    long = melt(ur, "ur_level")
    long = long.merge(melt(ur.shift(12), "ur_lag12"), on=["ym", "state"], how="left")
    long = long.merge(melt(ur.shift(-36), "ur_fwd36"), on=["ym", "state"], how="left")

    long["ur_rel_med"] = long["ur_level"] - long["ym"].map(med)
    long["ur_chg_12m"] = long["ur_level"] - long["ur_lag12"]
    long["ur_chg_fwd36"] = long["ur_fwd36"] - long["ur_level"]
    long = long.drop(columns=["ur_lag12", "ur_fwd36"])
    assert not long.duplicated(["ym", "state"]).any(), "panel key is not unique"
    return long, med


def attach_ur(X, meta, long, med):
    """Merge UR onto a feature matrix by (projectstate, approval month)."""
    n0 = len(X)
    key = pd.DataFrame({
        "state": meta.loc[X.index, "projectstate"].values,
        "ym": pd.to_datetime(meta.loc[X.index, "approvaldate"]).values.astype("datetime64[M]"),
    }, index=X.index)
    m = key.merge(long, on=["state", "ym"], how="left")
    m.index = X.index
    assert len(m) == n0, "merge changed the row count"

    # territories have no series: impute that month's cross-state median
    miss = m["ur_level"].isna()
    m["ur_imputed"] = miss.astype(int)
    if miss.any():
        fill_med = key.loc[miss, "ym"].map(med)
        m.loc[miss, "ur_level"] = fill_med.values
        m.loc[miss, "ur_rel_med"] = 0.0
        m.loc[miss, "ur_chg_12m"] = 0.0
        m.loc[miss, "ur_chg_fwd36"] = 0.0

    cols = UR_PRIMARY + UR_DROPPED + UR_FWD
    assert m[cols].isna().sum().sum() == 0, "UR still missing after imputation"
    return m[cols], int(miss.sum())


# ---------------------------------------------------------------- model fits
def spw(y):
    return float((y == 0).sum() / (y == 1).sum())


def fit_rf(Xtr, ytr, Xte, leaf):
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=leaf,
                                max_features="sqrt", class_weight="balanced",
                                n_jobs=-1, random_state=SEED).fit(Xtr, ytr)
    return rf.predict_proba(Xte)[:, 1], rf


def fit_xgb(Xtr, ytr, Xte, par):
    m = XGBClassifier(**par, subsample=0.8, colsample_bytree=0.8,
                      scale_pos_weight=spw(ytr), eval_metric="auc",
                      n_jobs=-1, random_state=SEED).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1], m


def probit_result(Xtr, ytr, Xte):
    """A statsmodels Probit result, for the SHAP coefficients.

    `fit_probit` in 21_flex_benchmarks returns (preds, diagnostics) and does not
    expose the fitted object, but the paper's SHAP protocol needs `.params`. So
    refit here on the same drop_degenerate columns, and assert the predictions
    match what was actually reported, so SHAP cannot silently describe a
    different model from the one in the AUC table.
    """
    import statsmodels.api as sm
    keep = drop_degenerate(Xtr)
    A = sm.add_constant(Xtr[keep].astype(float))
    res = sm.Probit(ytr, A).fit(disp=0, maxiter=200)
    p = np.asarray(res.predict(sm.add_constant(Xte[keep].astype(float),
                                               has_constant="add")), dtype=float)
    return p, res, keep


def fit_flex(Xtr, ytr, Xte, df):
    fd = FlexDesign(df).fit(Xtr)
    Ftr, Fte = fd.transform(Xtr), fd.transform(Xte)
    keep = drop_degenerate(Ftr)
    p, diag = fit_probit(Ftr[keep], ytr, Fte[keep], kind="probit")
    return p, diag


# ---------------------------------------------------------------- tuning (train only)
def cv_auc_rf(X, y, leaf):
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    s = []
    for a, b in cv.split(X, y):
        p, _ = fit_rf(X.iloc[a], y.iloc[a], X.iloc[b], leaf)
        s.append(ec.auc_rank(y.iloc[b], p))
    return float(np.mean(s)), float(np.std(s, ddof=1))


def cv_auc_xgb(X, y, par):
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    s = []
    for a, b in cv.split(X, y):
        p, _ = fit_xgb(X.iloc[a], y.iloc[a], X.iloc[b], par)
        s.append(ec.auc_rank(y.iloc[b], p))
    return float(np.mean(s)), float(np.std(s, ddof=1))


def cv_auc_flex(X, y, df):
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    s = []
    for a, b in cv.split(X, y):
        try:
            p, _ = fit_flex(X.iloc[a], y.iloc[a], X.iloc[b], df)
            s.append(ec.auc_rank(y.iloc[b], p))
        except Exception as e:                       # non-convergence: score it out
            log(f"      flex df={df} fold failed: {type(e).__name__}")
            s.append(np.nan)
    if np.all(np.isnan(s)):
        return -np.inf, 0.0
    return float(np.nanmean(s)), float(np.nanstd(s, ddof=1))


def one_se_pick(rows, simpler_first):
    """1-SE rule: simplest setting within one SE of the best mean CV AUC."""
    best = max(r["cv_auc"] for r in rows)
    sd = [r["sd"] for r in rows if r["cv_auc"] == best][0]
    ok = [r for r in rows if r["cv_auc"] >= best - sd]
    return sorted(ok, key=simpler_first)[0]


def tune(X, y, tag, trows):
    picks = {}
    rows = [dict(tag=tag, what="rf_leaf", value=L,
                 **dict(zip(("cv_auc", "sd"), cv_auc_rf(X, y, L)))) for L in RF_LEAF_GRID]
    picks["rf_leaf"] = int(one_se_pick(rows, lambda r: -r["value"])["value"])  # bigger leaf simpler
    trows += rows

    rows = [dict(tag=tag, what="xgb", value=json.dumps(p),
                 **dict(zip(("cv_auc", "sd"), cv_auc_xgb(X, y, p)))) for p in XGB_GRID]
    pick = one_se_pick(rows, lambda r: (json.loads(r["value"])["n_estimators"],
                                        json.loads(r["value"])["learning_rate"]))
    picks["xgb"] = json.loads(pick["value"])
    trows += rows

    rows = [dict(tag=tag, what="spline_df", value=d,
                 **dict(zip(("cv_auc", "sd"), cv_auc_flex(X, y, d)))) for d in DF_GRID]
    picks["spline_df"] = int(one_se_pick(rows, lambda r: r["value"])["value"])
    trows += rows

    log(f"    {tag}: rf_leaf {picks['rf_leaf']} | xgb {picks['xgb']} "
        f"| spline_df {picks['spline_df']}")
    return picks


# ---------------------------------------------------------------- SHAP
def group_of(c):
    """The paper's final grouping (10_rq3_table.py), plus the UR group."""
    if c in UR_PRIMARY + UR_FWD:
        return "local_conditions"
    if c == "guar_share" or c.startswith("processing_"):
        return "program_terms"
    for g in ("industry", "division", "business_age"):
        if c.startswith(g + "_"):
            return g
    return c


def shap_shares(Xtr, ytr, Xte, yte, models, pm_keep, pm_params, n=5000):
    """Mean |SHAP| share by field group, the paper's protocol."""
    import shap
    Xs, _, ys, _ = train_test_split(Xte, yte, train_size=n, stratify=yte,
                                    random_state=SEED)
    sv = {"probit": (Xs[pm_keep].astype(float) - Xtr[pm_keep].astype(float).mean())
          * pm_params[pm_keep]}
    for k in ("rf", "xgb"):
        v = shap.TreeExplainer(models[k]).shap_values(Xs)
        v = v[..., 1] if np.ndim(v) == 3 else v
        sv[k] = pd.DataFrame(v, index=Xs.index, columns=Xs.columns)
    out = {}
    for k, d in sv.items():
        mabs = d.T.groupby(group_of).sum().T.abs().mean()
        out[k] = 100 * mabs / mabs.sum()
    return out


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    log("--- phase 5d: local unemployment and the region shift ---")

    long, med = ur_panel()
    log(f"  FRED panel: {long['state'].nunique()} states, "
        f"{long['ym'].min().date()} to {long['ym'].max().date()}, {len(long):,} rows")

    X, y, meta = ec.build_frame()
    X_train, X_test, y_train, y_test = ec.verify_against_frozen(X, y, meta)
    sets = ec.option_b_sets(X_train, y_train, X_test, y_test, meta)
    rf_leaf_frozen, xgb_par_frozen = ec.tuned_params()

    # ---- build the three arms per regime
    data = {}
    for reg, (Xtr, ytr, Xte, yte) in sets.items():
        Utr, n_imp_tr = attach_ur(Xtr, meta, long, med)
        Ute, n_imp_te = attach_ur(Xte, meta, long, med)
        data[reg] = {
            "base": (Xtr, ytr, Xte, yte),
            "ur": (pd.concat([Xtr, Utr[UR_PRIMARY]], axis=1), ytr,
                   pd.concat([Xte, Ute[UR_PRIMARY]], axis=1), yte),
            "ur_fwd": (pd.concat([Xtr, Utr[UR_PRIMARY + UR_FWD]], axis=1), ytr,
                       pd.concat([Xte, Ute[UR_PRIMARY + UR_FWD]], axis=1), yte),
        }
        log(f"  {reg:4s} train {len(ytr):,}/{int(ytr.sum()):,} def  "
            f"test {len(yte):,}/{int(yte.sum()):,} def  "
            f"| UR imputed {n_imp_tr} train / {n_imp_te} test "
            f"({100*n_imp_te/len(yte):.2f}%)")
        # the dropped indicator is redundant: check it against division_other
        if "division_other" in Xtr.columns:
            same = int((Utr["ur_imputed"].to_numpy()
                        == Xtr["division_other"].to_numpy()).all())
            log(f"       ur_imputed identical to division_other: "
                f"{'yes, so dropped' if same else 'NO'}")
        # pre-registered check 5: no lookahead in base or ur
        for arm in ("base", "ur"):
            assert not set(UR_FWD) & set(data[reg][arm][0].columns), \
                f"{reg}/{arm} contains a lookahead feature"
        log(f"       base {data[reg]['base'][0].shape[1]} cols | "
            f"ur {data[reg]['ur'][0].shape[1]} | ur_fwd {data[reg]['ur_fwd'][0].shape[1]}")

    # ---- tune the UR arms (training data only); base reuses the frozen params
    # Picks are cached: tuning is the expensive stage and is deterministic given
    # the seed, so a rerun after a downstream bug reuses it instead of redoing
    # it. Delete phase5d_picks.json to force a retune.
    pick_file = OUT / "phase5d_picks.json"
    trows, picks = [], {}
    if pick_file.exists():
        with open(pick_file) as f:
            raw = json.load(f)
        picks = {tuple(k.split("|")): v for k, v in raw.items()}
        log(f"\n--- reusing cached tuning picks from {pick_file.name} ---")
        for k, v in sorted(picks.items()):
            log(f"    {'/'.join(k):12s}: rf_leaf {v['rf_leaf']} | xgb {v['xgb']} "
                f"| spline_df {v['spline_df']}")
    else:
        log("\n--- tuning the UR arms, 5-fold CV on training data only ---")
        for reg in ("high", "low"):
            picks[(reg, "base")] = {"rf_leaf": rf_leaf_frozen[reg],
                                    "xgb": xgb_par_frozen[reg], "spline_df": None}
            for arm in ("ur", "ur_fwd"):
                Xtr, ytr, _, _ = data[reg][arm]
                picks[(reg, arm)] = tune(Xtr, ytr, f"{reg}/{arm}", trows)
        pd.DataFrame(trows).to_csv(OUT / "phase5d_tuning.csv", index=False)

        # base arm needs a spline df too; tune it on the base features
        log("\n--- tuning spline df for the base arm ---")
        for reg in ("high", "low"):
            Xtr, ytr, _, _ = data[reg]["base"]
            rows = [dict(tag=f"{reg}/base", what="spline_df", value=d,
                         **dict(zip(("cv_auc", "sd"), cv_auc_flex(Xtr, ytr, d))))
                    for d in DF_GRID]
            picks[(reg, "base")]["spline_df"] = int(
                one_se_pick(rows, lambda r: r["value"])["value"])
            trows += rows
            log(f"    {reg}/base: spline_df {picks[(reg,'base')]['spline_df']}")
        pd.DataFrame(trows).to_csv(OUT / "phase5d_tuning.csv", index=False)
        with open(pick_file, "w") as f:
            json.dump({"|".join(k): v for k, v in picks.items()}, f, indent=2,
                      default=str)

    # ---- fit everything
    log("\n--- fitting ---")
    preds, arows, fitted, pmeta = {}, [], {}, {}
    for reg in ("high", "low"):
        for arm in ("base", "ur", "ur_fwd"):
            Xtr, ytr, Xte, yte = data[reg][arm]
            pk = picks[(reg, arm)]

            p_pro, m_pro = fit_probit(Xtr, ytr, Xte, kind="probit")
            p_flex, _ = fit_flex(Xtr, ytr, Xte, pk["spline_df"])
            p_rf, mdl_rf = fit_rf(Xtr, ytr, Xte, pk["rf_leaf"])
            p_xgb, mdl_xgb = fit_xgb(Xtr, ytr, Xte, pk["xgb"])

            for name, p in (("probit", p_pro), ("flex_probit", p_flex),
                            ("rf", p_rf), ("xgb", p_xgb)):
                preds[(reg, arm, name)] = np.asarray(p, dtype=float)
                arows.append({"regime": reg, "arm": arm, "model": name,
                              "auc": ec.auc_checked(yte, p),
                              "n_test": len(yte), "def_test": int(yte.sum())})
            fitted[(reg, arm)] = {"rf": mdl_rf, "xgb": mdl_xgb}
            pmeta[(reg, arm)] = m_pro
            log(f"  {reg:4s} {arm:7s} probit {arows[-4]['auc']:.4f} "
                f"flex {arows[-3]['auc']:.4f} rf {arows[-2]['auc']:.4f} "
                f"xgb {arows[-1]['auc']:.4f}")

    auc = pd.DataFrame(arows)
    auc.to_csv(OUT / "phase5d_auc.csv", index=False)

    # ---- pre-registered check 1: the base arm reproduces the paper
    log("\n--- check: base arm against the frozen AUCs ---")
    bad = []
    for (name, reg), want in FROZEN_BASE.items():
        got = auc.query("regime == @reg and arm == 'base' and model == @name")["auc"].iloc[0]
        ok = abs(round(got, 3) - want) < 1e-9
        log(f"  {name:6s} {reg:4s} {got:.4f} vs frozen {want:.3f}  "
            f"{'OK' if ok else 'MISMATCH'}")
        if not ok:
            bad.append((name, reg, got, want))
    if bad:
        raise AssertionError(f"base arm does not reproduce the paper: {bad}")

    # ---- paired bootstrap on the arm differences
    log("\n--- paired bootstrap, 1,000 draws, seed 42 ---")
    n_by = {r: len(data[r]["base"][3]) for r in ("high", "low")}
    bidx = ec.boot_indices(n_by, B=1000, seed=SEED)
    yv = {r: np.asarray(data[r]["base"][3], dtype=int) for r in ("high", "low")}

    erows = []
    for reg in ("high", "low"):
        for arm in ("ur", "ur_fwd"):
            for name in ("probit", "flex_probit", "rf", "xgb"):
                pa = preds[(reg, arm, name)]
                pb = preds[(reg, "base", name)]
                d = [ec.auc_rank(yv[reg][ix], pa[ix]) - ec.auc_rank(yv[reg][ix], pb[ix])
                     for ix in bidx[reg]]
                lo, hi = ec.pct_ci(d)
                est = ec.auc_rank(yv[reg], pa) - ec.auc_rank(yv[reg], pb)
                erows.append({"regime": reg, "arm": arm, "model": name, "delta_auc": est,
                              "ci_lo": lo, "ci_hi": hi,
                              "share_le_0": float(np.mean(np.asarray(d) <= 0))})
                log(f"  {reg:4s} {arm:7s} {name:12s} dAUC {est:+.4f} "
                    f"[{lo:+.4f}, {hi:+.4f}]")
    pd.DataFrame(erows).to_csv(OUT / "phase5d_deltas.csv", index=False)

    # ---- SHAP, base vs ur (the absorption question)
    log("\n--- SHAP shares, base vs ur ---")
    srows = []
    for reg in ("high", "low"):
        for arm in ("base", "ur"):
            Xtr, ytr, Xte, yte = data[reg][arm]
            p_chk, m, _ = probit_result(Xtr, ytr, Xte)
            # the SHAP Probit must be the same model as the reported one
            a_rep = ec.auc_rank(yte, preds[(reg, arm, "probit")])
            a_chk = ec.auc_rank(yte, p_chk)
            assert abs(a_rep - a_chk) < 1e-6, (
                f"{reg}/{arm}: SHAP probit AUC {a_chk:.6f} != reported {a_rep:.6f}")
            keep = [c for c in m.params.index if c != "const"]
            t = time.time()
            sh = shap_shares(Xtr, ytr, Xte, yte, fitted[(reg, arm)], keep, m.params)
            for k, s in sh.items():
                for grp, val in s.items():
                    srows.append({"regime": reg, "arm": arm, "model": k,
                                  "group": grp, "share_pct": float(val)})
            log(f"  {reg}/{arm} done in {time.time()-t:.0f}s")
    shp = pd.DataFrame(srows)
    shp.to_csv(OUT / "phase5d_shap.csv", index=False)

    # ---- the decision rules, applied mechanically
    log("\n--- decision rules (PREREG addendum 5) ---")
    piv = shp.pivot_table(index=["model", "group"], columns=["regime", "arm"],
                          values="share_pct")
    dec = []
    for mdl in ("probit", "rf", "xgb"):
        try:
            dh_b = piv.loc[(mdl, "division"), ("high", "base")]
            dh_u = piv.loc[(mdl, "division"), ("high", "ur")]
            dl_b = piv.loc[(mdl, "division"), ("low", "base")]
            dl_u = piv.loc[(mdl, "division"), ("low", "ur")]
        except KeyError:
            continue
        gap_b, gap_u = dh_b - dl_b, dh_u - dl_u
        fall = dh_b - dh_u
        shrink = (gap_b - gap_u) / gap_b if gap_b != 0 else np.nan
        d2 = bool(fall >= 2.0 and shrink >= 0.25)
        d3 = bool(abs(fall) < 1.0)
        uc = piv.loc[(mdl, "local_conditions"), ("high", "ur")] \
            if (mdl, "local_conditions") in piv.index else 0.0
        dec.append({"model": mdl, "div_high_base": dh_b, "div_high_ur": dh_u,
                    "div_low_base": dl_b, "div_low_ur": dl_u,
                    "gap_base": gap_b, "gap_ur": gap_u, "div_fall_high": fall,
                    "gap_shrink_frac": shrink, "ur_share_high": uc,
                    "D2_absorption": d2, "D3_orthogonal": bool(d3 and uc > 0)})
        log(f"  {mdl:6s} division high {dh_b:.1f} -> {dh_u:.1f} (fall {fall:+.1f} pp) | "
            f"high-low gap {gap_b:+.1f} -> {gap_u:+.1f} (shrink {100*shrink:.0f}%) | "
            f"UR share {uc:.1f} | D2 {'MET' if d2 else 'not met'}"
            f"{' | D3 orthogonal' if d3 and uc > 0 else ''}")
    pd.DataFrame(dec).to_csv(OUT / "phase5d_decisions.csv", index=False)

    # ---- D2 refinement: absorption beyond mechanical renormalisation -------
    # SHAP shares sum to 100, so adding a group that takes s% of the total
    # shrinks every other group by s% even if nothing was absorbed. The test
    # that means something compares each group's actual share in the ur model
    # against base * (100 - s) / 100. A ratio below 1 is absorption the
    # renormalisation does not explain.
    log("\n--- D2 refinement: is the fall more than renormalisation? ---")
    sh = shp.pivot_table(index=["model", "regime", "group"], columns="arm",
                         values="share_pct").fillna(0.0)
    adj = []
    for mdl in ("probit", "rf", "xgb"):
        for r in ("high", "low"):
            try:
                s_ur = float(sh.loc[(mdl, r, "local_conditions"), "ur"])
            except KeyError:
                continue
            log(f"  {mdl:6s} {r:4s}  local_conditions = {s_ur:.1f}% of the ur model")
            for grp in ("division", "industry", "rate", "log_loan_amt",
                        "program_terms", "business_age"):
                if (mdl, r, grp) not in sh.index:
                    continue
                b = float(sh.loc[(mdl, r, grp), "base"])
                a = float(sh.loc[(mdl, r, grp), "ur"])
                exp = b * (100 - s_ur) / 100
                ratio = a / exp if exp else np.nan
                absorbed = bool(ratio < 0.85)
                adj.append({"model": mdl, "regime": r, "group": grp,
                            "share_base": b, "share_ur": a,
                            "share_expected": exp, "ratio": ratio,
                            "ur_share": s_ur, "absorbed": absorbed})
                log(f"       {grp:14s} base {b:5.1f} expected {exp:5.1f} "
                    f"actual {a:5.1f} ratio {ratio:.2f}"
                    f"{'  <- absorbed' if absorbed else ''}")
            log("")
    pd.DataFrame(adj).to_csv(OUT / "phase5d_absorption.csv", index=False)

    d1 = []
    for r in erows:
        if r["arm"] != "ur":
            continue
        met = bool(r["delta_auc"] >= 0.002 and r["ci_lo"] > 0)
        d1.append({**r, "D1_predictive": met})
        log(f"  D1 {r['regime']:4s} {r['model']:12s} dAUC {r['delta_auc']:+.4f} "
            f"{'MET' if met else 'not met'}")
    pd.DataFrame(d1).to_csv(OUT / "phase5d_d1.csv", index=False)

    # ---- secondary: fair matched design, AUC only
    log("\n--- secondary: fair matched design, AUC only, base vs ur ---")
    srows2 = []
    Xc = ec.common_spec(X_train.drop(columns="high_rate"))
    reg_tr = meta.loc[X_train.index, "regime"]
    reg_te = meta.loc[X_test.index, "regime"]
    Xc_te = ec.common_spec(X_test.drop(columns="high_rate"))
    n_def = int(y_train[(reg_tr == "high").values].sum())
    n_loans = 43000
    for reg in ("high", "low"):
        mtr = (reg_tr == reg).values
        Xm, ym = ec.matched_subset(Xc[mtr], y_train[mtr], n_loans, n_def, seed=SEED)
        mte = (reg_te == reg).values
        Xte_r, yte_r = Xc_te[mte], y_test[mte]
        Um, _ = attach_ur(Xm, meta, long, med)
        Ute, _ = attach_ur(Xte_r, meta, long, med)
        for arm, cols in (("base", []), ("ur", UR_PRIMARY)):
            Xa = pd.concat([Xm] + ([Um[cols]] if cols else []), axis=1)
            Xb = pd.concat([Xte_r] + ([Ute[cols]] if cols else []), axis=1)
            pk = picks[(reg, arm if arm == "ur" else "base")]
            p_pro, _ = fit_probit(Xa, ym, Xb, kind="probit")
            p_rf, _ = fit_rf(Xa, ym, Xb, pk["rf_leaf"])
            p_xgb, _ = fit_xgb(Xa, ym, Xb, pk["xgb"])
            for name, p in (("probit", p_pro), ("rf", p_rf), ("xgb", p_xgb)):
                srows2.append({"regime": reg, "arm": arm, "model": name,
                               "auc": ec.auc_checked(yte_r, p),
                               "n_train": len(ym), "def_train": int(ym.sum())})
            log(f"  {reg:4s} {arm:5s} (matched {len(ym):,}/{int(ym.sum()):,}) "
                f"probit {srows2[-3]['auc']:.4f} rf {srows2[-2]['auc']:.4f} "
                f"xgb {srows2[-1]['auc']:.4f}")
    pd.DataFrame(srows2).to_csv(OUT / "phase5d_matched_auc.csv", index=False)

    log("\nREMINDER: the ur_fwd arm uses unemployment measured 36 months AFTER")
    log("approval. It is not available at approval and is not a predictive gain.")
    log(f"\nwrote ext/output/phase5d_*  ({time.time()-t0:.0f}s total)")
    (OUT / "phase5d_run.log").write_text("\n".join(LOG), encoding="utf-8")
    ec.write_env("phase5d_env.json")


if __name__ == "__main__":
    main()
