"""Phase 3-alt: both high-rate episodes on the feature set that exists in both.

Phase 3 as pre-registered is impossible: InitialInterestRate is 100% missing for
approvals 2004-2007 and 89.1% missing in 2008, so the 2004-06 hiking cycle
cannot be modelled with `rate` in the specification. See PREREG addendum 3.

What this does instead: drop `rate` and `variable_rate`, keep everything else,
and ask whether the ML edge shows up in a second high-rate episode on the common
feature set.

  ep2004  approvals 2004-07-01 to 2006-06-30. The Fed funds target went from
          1.00% to 5.25% between Jun 2004 and Jun 2006, so this is the hiking
          phase, the same thing the paper's window is for 2022-23.
  ep2022  approvals 2022-03-01 to 2023-06-30. The paper's high regime.
  low     the paper's low regime (2009-15, 2020-21), as a no-rate anchor.

A length-matched variant of ep2004 (2005-03 to 2006-06, the same 16 months as
the paper's window) is reported as a sensitivity.

Everything is matched: dummies and rare-lumping are computed on the pooled data
so the columns align, any feature that is degenerate in one episode is dropped
from all of them symmetrically, and the training sets are matched on loans and
defaults. Hyperparameters are tuned per group by 5-fold CV on training data only.

NO result here is comparable to the paper's headline numbers: the feature set is
smaller. Every no-rate edge is reported against a no-rate benchmark on the same
episode.

Writes ext/output/phase3alt_*.csv.
"""
import json
import sys
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import SplineTransformer
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ext_common as ec
from importlib import import_module

flexmod = import_module("21_flex_benchmarks")
fit_probit = flexmod.fit_probit

warnings.filterwarnings("ignore")

SEED = 42
B = 1000
DF_GRID = [3, 4, 5, 6]
LEAF_GRID = [10, 25, 50, 100, 200]
XGB_DEPTH, XGB_LR, XGB_TREES = [2, 3, 4, 5], [0.03, 0.1], [200, 400, 800]
MODELS = ["probit", "flex_probit", "rf", "xgb"]
OUT = ec.OUT

EPISODES = {
    "ep2004": ("2004-07-01", "2006-06-30"),
    "ep2004_16mo": ("2005-03-01", "2006-06-30"),
    "ep2022": ("2022-03-01", "2023-06-30"),
}

NUMERIC = ["log_loan_amt", "guar_share", "jobs"]          # no rate
BINARY = ["corporation", "collateral", "revolver", "franchise"]   # no variable_rate
CATEGORY = ["business_age", "industry", "division", "processing"]


class NoRateFlex:
    """Splines on log_loan_amt plus the log_loan_amt x collateral interaction.

    Same construction as 21_flex_benchmarks.FlexDesign but with the rate blocks
    removed, since rate does not exist in the 2004-06 episode. Centring and
    z-scoring are span-preserving, so AUCs are unaffected and the coefficients
    stay readable.
    """

    def __init__(self, df):
        self.df = df

    def _raw(self, X):
        Bl = self.st.transform(X[["log_loan_amt"]].astype(float).to_numpy())
        parts = [X.drop(columns=["log_loan_amt"])]
        gen = {"s_lla": Bl}
        # collateral is dropped by the prevalence screen in the episode
        # comparison (11% in 2004-06 vs 78% in 2022-23), so the interaction
        # only exists when the column survived
        if "collateral" in X.columns:
            gen["i_llaxcoll"] = Bl * X[["collateral"]].to_numpy(dtype=float)
        for tag, M in gen.items():
            parts.append(pd.DataFrame(M, index=X.index,
                                      columns=[f"{tag}_{i}" for i in range(self.df)]))
        return pd.concat(parts, axis=1).astype(float)

    def fit(self, X):
        self.st = SplineTransformer(n_knots=self.df - 1, degree=3, include_bias=False,
                                    knots="quantile", extrapolation="constant")
        self.st.fit(X[["log_loan_amt"]].astype(float).to_numpy())
        raw = self._raw(X)
        self.gen = [c for c in raw.columns if c.startswith(("s_", "i_"))]
        self.mu = raw[self.gen].mean()
        self.sd = raw[self.gen].std().replace(0.0, 1.0)
        return self

    def transform(self, X):
        out = self._raw(X)
        out[self.gen] = (out[self.gen] - self.mu) / self.sd
        return out


def build():
    """No-rate feature matrix over every group, dummies on the pooled data."""
    df = pd.read_csv(ec.ROOT / "sba7a_clean.csv", low_memory=False)
    df["approvaldate"] = pd.to_datetime(df["approvaldate"], errors="coerce")

    grp = pd.Series("other", index=df.index, dtype=object)
    for name, (a, b) in EPISODES.items():
        if name == "ep2004_16mo":
            continue
        grp[df["approvaldate"].between(a, b)] = name
    grp[df["regime"] == "low"] = "low"
    a, b = EPISODES["ep2004_16mo"]
    in16 = df["approvaldate"].between(a, b)
    df["group"] = grp
    df["in_ep2004_16mo"] = in16

    def num(c):
        return pd.to_numeric(df[c].astype(str).str.replace(r"[$,]", "", regex=True),
                             errors="coerce")

    df["log_loan_amt"] = np.log(num("grossapproval"))
    df["guar_share"] = num("sbaguaranteedapproval") / num("grossapproval")
    df["jobs"] = num("jobssupported")
    df["term_raw"] = num("terminmonths")

    def yes(c, v="Y"):
        return (df[c].astype(str).str.strip().str.upper() == v).astype(int)

    df["corporation"] = yes("businesstype", "CORPORATION")
    df["collateral"] = yes("collateralind")
    df["revolver"] = yes("revolverstatus")
    df["franchise"] = df["franchisecode"].notna().astype(int)

    df = df[df["group"].isin(["ep2004", "ep2022", "low"])].copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    before = len(df)
    df = df.dropna(subset=NUMERIC)
    # no rate filter is possible here; keep the term sanity check only
    df = df[df["term_raw"] > 0].copy()
    print(f"  filters: {before:,} -> {len(df):,}")
    df["jobs"] = df["jobs"].clip(upper=df["jobs"].quantile(0.99))

    df["business_age"] = df["businessage"].str.strip().map(ec.AGE_MAP).fillna("unanswered")
    df["industry"] = df["naicscode"].astype(str).str[:2]
    df["division"] = df["projectstate"].map(ec.STATE_TO_DIV).fillna("other")
    df["processing"] = df["processingmethod"].astype(str).str.strip()
    for c in ["industry", "processing"]:
        sh = df[c].value_counts(normalize=True)
        df.loc[df[c].isin(sh[sh < 0.005].index), c] = "other"

    X = pd.get_dummies(df[NUMERIC + BINARY + CATEGORY], columns=CATEGORY,
                       drop_first=True, dtype=int)
    y = df["default_3yr"]
    info = df[["group", "in_ep2004_16mo", "approvaldate", "approval_year"]].copy()
    return X, y, info


def drop_degenerate_everywhere(X, info, groups, log, episodes=("ep2004", "ep2022"),
                               pp_limit=0.25, ratio_flag=2.0):
    """Screen columns for cross-episode comparability (PREREG addendum 4).

    Three rules, applied symmetrically to every group:
      1. constant inside any episode            -> drop
      2. binary prevalence differs by > 25 pp
         between the two episodes                -> drop (reporting change,
                                                   not an economic difference)
      3. prevalence ratio > 2 without breaching
         rule 2                                  -> keep, but report it
    """
    masks = {g: (info["group"] == g).values for g in groups}
    bad, flagged, rows = set(), [], []

    for c in X.columns:
        prev = {g: float(X.loc[masks[g], c].mean()) for g in groups}
        nun = {g: int(X.loc[masks[g], c].nunique()) for g in groups}
        is_binary = set(np.unique(X[c])) <= {0, 1}
        reason = ""
        if any(v <= 1 for v in nun.values()):
            bad.add(c)
            reason = "constant in an episode"
        elif is_binary:
            a, b_ = prev[episodes[0]], prev[episodes[1]]
            if abs(a - b_) > pp_limit:
                bad.add(c)
                reason = f"prevalence gap {100 * abs(a - b_):.1f}pp > {100 * pp_limit:.0f}pp"
            else:
                hi, lo = max(a, b_), min(a, b_)
                if lo > 0 and hi / lo > ratio_flag:
                    flagged.append(c)
                    reason = f"ratio {hi / lo:.2f} (kept, flagged)"
        rows.append({"column": c, "binary": is_binary, "action":
                     "DROP" if c in bad else ("FLAG" if c in flagged else "keep"),
                     "reason": reason, **{f"prev_{g}": round(prev[g], 5) for g in groups}})

    pd.DataFrame(rows).to_csv(OUT / "phase3alt_feature_screen.csv", index=False)
    log(f"  feature screen: {len(bad)} dropped, {len(flagged)} flagged, "
        f"{X.shape[1] - len(bad)} kept")
    for c in sorted(bad):
        r = [x for x in rows if x["column"] == c][0]
        log(f"    DROP {c:28s} {r['reason']:42s} "
            + " ".join(f"{g}={r[f'prev_{g}']:.4f}" for g in groups))
    for c in flagged:
        r = [x for x in rows if x["column"] == c][0]
        log(f"    FLAG {c:28s} {r['reason']:42s} "
            + " ".join(f"{g}={r[f'prev_{g}']:.4f}" for g in groups))
    return X.drop(columns=sorted(bad))


def tune(Xtr, ytr, tag, log):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    picks, rows = {}, []

    t = []
    for d in DF_GRID:
        f = []
        for a, b_ in cv.split(Xtr, ytr):
            Xa, Xb = Xtr.iloc[a], Xtr.iloc[b_]
            ya, yb = ytr.iloc[a], ytr.iloc[b_]
            fd = NoRateFlex(d).fit(Xa)
            p, _ = fit_probit(fd.transform(Xa), ya, fd.transform(Xb), "probit")
            f.append(ec.auc_checked(yb, p))
        t.append({"df": d, "cv_auc": float(np.mean(f))})
    t = pd.DataFrame(t)
    picks["spline_df"] = int(t.loc[t["cv_auc"].idxmax(), "df"])
    rows += [{"tag": tag, "what": "spline_df", "setting": r.df, "cv_auc": r.cv_auc}
             for r in t.itertuples()]

    t = []
    for leaf in LEAF_GRID:
        s = cross_val_score(RandomForestClassifier(
            n_estimators=200, min_samples_leaf=leaf, max_features="sqrt",
            class_weight="balanced", n_jobs=-1, random_state=SEED),
            Xtr, ytr, cv=cv, scoring="roc_auc")
        t.append({"min_leaf": leaf, "cv_auc": s.mean(), "sd": s.std()})
    t = pd.DataFrame(t)
    best = t.loc[t["cv_auc"].idxmax()]
    cut = best["cv_auc"] - best["sd"] / np.sqrt(5)
    picks["rf_leaf"] = int(t[t["cv_auc"] >= cut]
                           .sort_values("min_leaf", ascending=False).iloc[0].min_leaf)
    rows += [{"tag": tag, "what": "rf_leaf", "setting": r.min_leaf, "cv_auc": r.cv_auc}
             for r in t.itertuples()]

    spw = (ytr == 0).sum() / (ytr == 1).sum()
    t = []
    for d, lr, n in product(XGB_DEPTH, XGB_LR, XGB_TREES):
        s = cross_val_score(XGBClassifier(
            n_estimators=n, max_depth=d, learning_rate=lr, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="auc",
            n_jobs=-1, random_state=SEED), Xtr, ytr, cv=cv, scoring="roc_auc")
        t.append({"depth": d, "lr": lr, "trees": n, "cv_auc": s.mean(), "sd": s.std()})
    t = pd.DataFrame(t)
    best = t.loc[t["cv_auc"].idxmax()]
    cut = best["cv_auc"] - best["sd"] / np.sqrt(5)
    ok = t[t["cv_auc"] >= cut].sort_values(["depth", "trees"]).iloc[0]
    picks["xgb"] = {"max_depth": int(ok.depth), "learning_rate": float(ok.lr),
                    "n_estimators": int(ok.trees)}
    rows += [{"tag": tag, "what": f"xgb_d{r.depth}_lr{r.lr}_n{r.trees}",
              "setting": np.nan, "cv_auc": r.cv_auc} for r in t.itertuples()]
    log(f"    {tag}: spline_df {picks['spline_df']} | rf_leaf {picks['rf_leaf']} "
        f"| xgb {picks['xgb']}")
    return picks, rows


def fit_all(Xtr, ytr, Xte, picks):
    out = {}
    out["probit"] = fit_probit(Xtr, ytr, Xte, "probit")[0]
    fd = NoRateFlex(picks["spline_df"]).fit(Xtr)
    out["flex_probit"] = fit_probit(fd.transform(Xtr), ytr, fd.transform(Xte), "probit")[0]
    out["rf"] = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=picks["rf_leaf"], max_features="sqrt",
        class_weight="balanced", n_jobs=-1, random_state=SEED
    ).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    spw = (ytr == 0).sum() / (ytr == 1).sum()
    out["xgb"] = XGBClassifier(
        **picks["xgb"], subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
        eval_metric="auc", n_jobs=-1, random_state=SEED
    ).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    return out


def edges_with_ci(ys, preds, groups, log, label):
    rows = []
    idx = {g: None for g in groups}
    rng_sets = ec.boot_indices({g: len(ys[g]) for g in groups}, B=B, seed=SEED,
                               order=tuple(groups))
    draws = {}
    for g in groups:
        a = {m: np.empty(B) for m in MODELS}
        for b in range(B):
            ib = rng_sets[g][b]
            yb = ys[g][ib]
            for m in MODELS:
                a[m][b] = ec.auc_rank(yb, preds[g][m][ib])
        draws[g] = a
    for g in groups:
        for ml in ["rf", "xgb"]:
            for bm in ["probit", "flex_probit"]:
                pt = ec.auc_rank(ys[g], preds[g][ml]) - ec.auc_rank(ys[g], preds[g][bm])
                arr = draws[g][ml] - draws[g][bm]
                lo, hi = ec.pct_ci(arr)
                rows.append({"table": label, "group": g, "ml": ml, "benchmark": bm,
                             "edge": pt, "ci_lo": lo, "ci_hi": hi,
                             "share_le_0": float((arr <= 0).mean())})
                log(f"    {g:12s} {ml.upper():4s}-{bm:12s} {pt:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    return rows, draws


def main():
    logf = open(OUT / "phase3alt_run.log", "w")

    def log(s=""):
        print(s, flush=True)
        logf.write(str(s) + "\n")
        logf.flush()

    ec.write_env("phase3alt_env.json")
    log("--- building the no-rate feature set (rate and variable_rate dropped) ---")
    X, y, info = build()
    GROUPS = ["ep2004", "ep2022", "low"]
    for g in GROUPS:
        m = (info["group"] == g).values
        log(f"  {g:8s} {int(m.sum()):>7,} loans  {int(y[m].sum()):>6,} defaults  "
            f"rate {y[m].mean():.3%}  "
            f"{info.loc[m, 'approvaldate'].min().date()} to "
            f"{info.loc[m, 'approvaldate'].max().date()}")
    X = drop_degenerate_everywhere(X, info, GROUPS, log)
    log(f"  final no-rate design: {X.shape[1]} columns")
    assert "rate" not in X.columns and "variable_rate" not in X.columns

    # 70/30 split inside each group
    sets = {}
    for g in GROUPS:
        m = (info["group"] == g).values
        Xg, yg = X[m], y[m]
        Xa, Xb, ya, yb = train_test_split(Xg, yg, test_size=0.3, random_state=SEED,
                                          stratify=yg)
        sets[g] = {"Xtr": Xa, "ytr": ya, "Xte": Xb, "yte": yb}

    # match the two episodes' training sets on loans and defaults
    n_loans = min(len(sets["ep2004"]["ytr"]), len(sets["ep2022"]["ytr"]))
    n_def = min(int(sets["ep2004"]["ytr"].sum()), int(sets["ep2022"]["ytr"].sum()))
    for g in GROUPS:
        avail0 = int((sets[g]["ytr"] == 0).sum())
        nl = min(n_loans, n_def + avail0)
        Xa, ya = ec.matched_subset(sets[g]["Xtr"], sets[g]["ytr"], nl, n_def, seed=SEED)
        sets[g]["Xtr_m"], sets[g]["ytr_m"] = Xa, ya
        log(f"  matched train {g:8s} {len(ya):>7,} loans / {int(ya.sum()):>5,} defaults "
            f"(rate {ya.mean():.3%})")

    log("\n--- tuning per group, CV on training data only ---")
    picks, trows = {}, []
    for g in GROUPS:
        p, r = tune(sets[g]["Xtr_m"], sets[g]["ytr_m"], g, log)
        picks[g], trows = p, trows + r
    pd.DataFrame(trows).to_csv(OUT / "phase3alt_tuning.csv", index=False)
    with open(OUT / "phase3alt_picks.json", "w") as f:
        json.dump(picks, f, indent=2, default=str)

    # ---- within-episode ----
    log("\n--- within-group, matched training sets ---")
    preds, ys = {}, {}
    arows = []
    for g in GROUPS:
        p = fit_all(sets[g]["Xtr_m"], sets[g]["ytr_m"], sets[g]["Xte"], picks[g])
        preds[g], ys[g] = p, np.asarray(sets[g]["yte"])
        for m in MODELS:
            arows.append({"table": "within", "group": g, "model": m,
                          "auc": ec.auc_rank(ys[g], p[m]),
                          "n_test": len(ys[g]), "def_test": int(ys[g].sum())})
        log(f"  {g:8s} test {len(ys[g]):>7,} / {int(ys[g].sum()):>5,} def | "
            + " ".join(f"{m} {ec.auc_rank(ys[g], p[m]):.4f}" for m in MODELS))
    erows, _ = edges_with_ci(ys, preds, GROUPS, log, "within")

    # ---- pooled high-rate episodes ----
    log("\n--- pooled: both high-rate episodes together ---")
    Xp = pd.concat([sets["ep2004"]["Xtr_m"], sets["ep2022"]["Xtr_m"]])
    yp = pd.concat([sets["ep2004"]["ytr_m"], sets["ep2022"]["ytr_m"]])
    Xq = pd.concat([sets["ep2004"]["Xte"], sets["ep2022"]["Xte"]])
    yq = pd.concat([sets["ep2004"]["yte"], sets["ep2022"]["yte"]])
    pp, pr = tune(Xp, yp, "pooled", log)
    trows += pr
    p = fit_all(Xp, yp, Xq, pp)
    for m in MODELS:
        arows.append({"table": "pooled", "group": "pooled", "model": m,
                      "auc": ec.auc_rank(yq, p[m]), "n_test": len(yq),
                      "def_test": int(yq.sum())})
    log(f"  pooled test {len(yq):,} / {int(yq.sum()):,} def | "
        + " ".join(f"{m} {ec.auc_rank(yq, p[m]):.4f}" for m in MODELS))
    er2, _ = edges_with_ci({"pooled": np.asarray(yq)}, {"pooled": p}, ["pooled"],
                           log, "pooled")
    erows += er2

    # ---- cross-episode transfer ----
    log("\n--- cross-episode transfer (train one, test the other) ---")
    for a, b_ in [("ep2004", "ep2022"), ("ep2022", "ep2004")]:
        p = fit_all(sets[a]["Xtr_m"], sets[a]["ytr_m"], sets[b_]["Xte"], picks[a])
        yt = np.asarray(sets[b_]["yte"])
        for m in MODELS:
            auc = ec.auc_rank(yt, p[m])
            within = [r for r in arows if r["table"] == "within"
                      and r["group"] == b_ and r["model"] == m][0]["auc"]
            arows.append({"table": "transfer", "group": f"{a}->{b_}", "model": m,
                          "auc": auc, "n_test": len(yt), "def_test": int(yt.sum()),
                          "within_auc": within, "drop": auc - within})
        log(f"  {a} -> {b_}: " + " ".join(
            f"{m} {ec.auc_rank(yt, p[m]):.4f}" for m in MODELS))
        er3, _ = edges_with_ci({f"{a}->{b_}": yt}, {f"{a}->{b_}": p},
                               [f"{a}->{b_}"], log, "transfer")
        erows += er3

    # ---- 16-month sensitivity ----
    log("\n--- sensitivity: ep2004 restricted to the same 16 months as the paper's window ---")
    m16 = ((info["group"] == "ep2004") & info["in_ep2004_16mo"]).values
    X16, y16 = X[m16], y[m16]
    log(f"  ep2004_16mo: {len(y16):,} loans, {int(y16.sum()):,} defaults "
        f"(rate {y16.mean():.3%})")
    if int(y16.sum()) > 200:
        Xa, Xb, ya, yb = train_test_split(X16, y16, test_size=0.3, random_state=SEED,
                                          stratify=y16)
        nd = min(n_def, int(ya.sum()))
        nl = min(n_loans, nd + int((ya == 0).sum()))
        Xa, ya = ec.matched_subset(Xa, ya, nl, nd, seed=SEED)
        p16, r16 = tune(Xa, ya, "ep2004_16mo", log)
        trows += r16
        p = fit_all(Xa, ya, Xb, p16)
        for m in MODELS:
            arows.append({"table": "sensitivity_16mo", "group": "ep2004_16mo",
                          "model": m, "auc": ec.auc_rank(yb, p[m]),
                          "n_test": len(yb), "def_test": int(yb.sum())})
        er4, _ = edges_with_ci({"ep2004_16mo": np.asarray(yb)}, {"ep2004_16mo": p},
                               ["ep2004_16mo"], log, "sensitivity_16mo")
        erows += er4
    else:
        log("  too few defaults, skipped")

    pd.DataFrame(arows).to_csv(OUT / "phase3alt_auc.csv", index=False)
    pd.DataFrame(erows).to_csv(OUT / "phase3alt_edges.csv", index=False)
    pd.DataFrame(trows).to_csv(OUT / "phase3alt_tuning.csv", index=False)

    log("\nREMINDER: these are no-rate models. None of these AUCs or edges is")
    log("comparable to the paper's headline numbers, which include rate.")
    log("\nwrote ext/output/phase3alt_*")
    logf.close()


if __name__ == "__main__":
    main()
