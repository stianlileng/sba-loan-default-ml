"""Phase 7c, 7d, 7g: better inference on the paper's headline edges.

Three things, all on the paper's own frozen split and frozen predictions:

7g  DeLong standard errors for every paired AUC difference. Analytic, standard
    in the ROC literature, and an independent check that the bootstrap CIs are
    not an artifact of the resampling code.

7c  A test for the high-minus-low difference. PREREG said a permutation test on
    the regime label. I am not running that: permuting the label pools loans
    scored by the high-trained models with loans scored by the low-trained
    models, and the AUC of such a mixed set depends on how two different
    models' score scales happen to line up, so the null distribution would not
    mean what it claims to. The two test sets are disjoint, which gives a
    cleaner exact alternative: the two regime edges are independent, so
    Var(edge_high - edge_low) = Var(edge_high) + Var(edge_low), and DeLong
    supplies both terms. That yields a proper z test with no resampling.
    Reported next to the bootstrap, which makes the same independence
    assumption in its high-minus-low difference.

7d  Lender-clustered bootstrap CIs on the paper's split. Same-lender loans
    share underwriting, so the iid bootstrap probably understates the standard
    errors. Resample lenders with replacement, pool their loans, recompute.

Writes ext/output/phase7_inference_*.csv.
"""
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ext_common as ec
from importlib import import_module

val = import_module("25_validation")
lender_id = val.lender_id

warnings.filterwarnings("ignore")

B = 1000
SEED = 42
REGIMES = ("high", "low")
OUT = ec.OUT


# ---------------- DeLong ----------------
def delong_cov(y, scores):
    """DeLong AUC vector and covariance matrix for several models on one sample.

    scores: dict name -> prediction array. Returns (aucs Series, cov DataFrame).
    Structural components follow DeLong, DeLong and Clarke-Pearson (1988):
      V10[i] = share of negatives that model ranks below positive i (ties 1/2)
      V01[j] = share of positives that model ranks above negative j (ties 1/2)
      Cov(AUC) = S10/n1 + S01/n0
    """
    y = np.asarray(y)
    names = list(scores)
    pos_mask, neg_mask = y == 1, y == 0
    n1, n0 = int(pos_mask.sum()), int(neg_mask.sum())
    if n1 < 2 or n0 < 2:
        raise ValueError("need at least 2 positives and 2 negatives")

    V10 = np.empty((n1, len(names)))
    V01 = np.empty((n0, len(names)))
    aucs = {}
    for k, nm in enumerate(names):
        s = np.asarray(scores[nm], dtype=float)
        pos, neg = s[pos_mask], s[neg_mask]
        ns = np.sort(neg)
        lo = np.searchsorted(ns, pos, side="left")
        hi = np.searchsorted(ns, pos, side="right")
        V10[:, k] = (lo + 0.5 * (hi - lo)) / n0
        ps = np.sort(pos)
        lo2 = np.searchsorted(ps, neg, side="left")
        hi2 = np.searchsorted(ps, neg, side="right")
        greater = n1 - hi2
        V01[:, k] = (greater + 0.5 * (hi2 - lo2)) / n1
        a1, a2 = V10[:, k].mean(), V01[:, k].mean()
        assert abs(a1 - a2) < 1e-9, f"{nm}: V10 and V01 disagree ({a1} vs {a2})"
        aucs[nm] = float(a1)

    S10 = np.cov(V10, rowvar=False, ddof=1)
    S01 = np.cov(V01, rowvar=False, ddof=1)
    S10 = np.atleast_2d(S10)
    S01 = np.atleast_2d(S01)
    cov = S10 / n1 + S01 / n0
    return pd.Series(aucs), pd.DataFrame(cov, index=names, columns=names)


def delong_diff(aucs, cov, a, b):
    """Point estimate, SE, z and p for AUC(a) - AUC(b) on the same sample."""
    d = aucs[a] - aucs[b]
    v = cov.loc[a, a] + cov.loc[b, b] - 2 * cov.loc[a, b]
    se = float(np.sqrt(max(v, 0.0)))
    z = d / se if se > 0 else np.nan
    return d, se, z, float(2 * norm.sf(abs(z))) if se > 0 else np.nan


def cluster_boot_edges(y, preds, groups, pairs, B=B, seed=SEED):
    """Lender-clustered bootstrap of AUC differences."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    keys = sorted({m for p in pairs for m in p})
    acc = {m: np.full(B, np.nan) for m in keys}
    dropped, ns = 0, []
    for b in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        ib = np.concatenate([members[g] for g in pick])
        yb = y[ib]
        ns.append(len(ib))
        if yb.sum() < 2 or (len(yb) - yb.sum()) < 2:
            dropped += 1
            continue
        for m in keys:
            acc[m][b] = ec.auc_rank(yb, preds[m][ib])
    return acc, dropped, int(np.median(ns)), len(uniq)


def main():
    logf = open(OUT / "phase7_inference_run.log", "w")

    def log(s=""):
        print(s, flush=True)
        logf.write(str(s) + "\n")
        logf.flush()

    ec.write_env("phase7_env.json")
    log("--- rebuild and verify against frozen split ---")
    X, y, meta = ec.build_frame()
    ec.verify_against_frozen(X, y, meta)
    meta = meta.copy()
    meta["lender"] = lender_id(meta)

    with open(ec.ROOT / "optionB_tuned_results.pkl", "rb") as f:
        tuned = pickle.load(f)["results"]
    # flexible benchmarks from phase 1, same frozen test rows
    with open(OUT / "phase1_preds.pkl", "rb") as f:
        p1 = pickle.load(f)["preds"]

    preds, ys, grps = {}, {}, {}
    for r in REGIMES:
        idx = tuned[r]["y"].index
        ys[r] = np.asarray(tuned[r]["y"])
        grps[r] = meta.loc[idx, "lender"].to_numpy()
        preds[r] = {"probit": np.asarray(tuned[r]["probit"]),
                    "rf": np.asarray(tuned[r]["rf"]),
                    "xgb": np.asarray(tuned[r]["xgb"]),
                    "flex_probit": np.asarray(p1[r]["B1_flex_probit"]),
                    "l2_logit": np.asarray(p1[r]["B3_l2_logit"])}
        assert np.array_equal(ys[r], np.asarray(p1[r]["y"])), f"{r}: test rows differ"
        log(f"  {r:4s} test {len(ys[r]):,} loans, {int(ys[r].sum()):,} defaults, "
            f"{pd.Series(grps[r]).nunique():,} lenders")

    MODELS = ["probit", "flex_probit", "l2_logit", "rf", "xgb"]
    PAIRS = [(ml, bm) for ml in ["rf", "xgb"] for bm in ["probit", "flex_probit", "l2_logit"]]

    # ---------------- 7g DeLong ----------------
    log(f"\n{'=' * 90}\n7g  DeLong standard errors (analytic)")
    aucs, cov = {}, {}
    for r in REGIMES:
        aucs[r], cov[r] = delong_cov(ys[r], {m: preds[r][m] for m in MODELS})
        log(f"\n  {r} AUC: " + "  ".join(f"{m} {aucs[r][m]:.4f}" for m in MODELS))
        log(f"  {r} DeLong SE: " + "  ".join(
            f"{m} {np.sqrt(cov[r].loc[m, m]):.4f}" for m in MODELS))

    rows = []
    for ml, bm in PAIRS:
        rec = {"ml": ml, "benchmark": bm}
        for r in REGIMES:
            d, se, z, p = delong_diff(aucs[r], cov[r], ml, bm)
            rec[f"{r}_edge"] = d
            rec[f"{r}_se"] = se
            rec[f"{r}_ci_lo"] = d - 1.959964 * se
            rec[f"{r}_ci_hi"] = d + 1.959964 * se
            rec[f"{r}_z"] = z
            rec[f"{r}_p"] = p
        dh = rec["high_edge"] - rec["low_edge"]
        seh = float(np.sqrt(rec["high_se"] ** 2 + rec["low_se"] ** 2))
        zh = dh / seh
        rec.update({"hl_edge": dh, "hl_se": seh,
                    "hl_ci_lo": dh - 1.959964 * seh, "hl_ci_hi": dh + 1.959964 * seh,
                    "hl_z": zh, "hl_p": float(2 * norm.sf(abs(zh)))})
        rows.append(rec)
    dl = pd.DataFrame(rows)
    dl.to_csv(OUT / "phase7_inference_delong.csv", index=False)

    log(f"\n{'=' * 90}\n7c  high minus low, DeLong z test (test sets are disjoint, so "
        "variances add)")
    for _, r_ in dl.iterrows():
        log(f"  {r_.ml.upper():4s}-{r_.benchmark:12s} "
            f"high {r_.high_edge:+.4f} (se {r_.high_se:.4f}, p {r_.high_p:.2e})  "
            f"low {r_.low_edge:+.4f} (se {r_.low_se:.4f}, p {r_.low_p:.2e})  "
            f"high-low {r_.hl_edge:+.4f} [{r_.hl_ci_lo:+.4f}, {r_.hl_ci_hi:+.4f}] "
            f"z {r_.hl_z:+.2f} p {r_.hl_p:.4f}")

    # ---------------- 7d lender-clustered bootstrap ----------------
    log(f"\n{'=' * 90}\n7d  lender-clustered bootstrap vs iid bootstrap (B={B}, seed {SEED})")
    crows = []
    cdraws, info = {}, {}
    for r in REGIMES:
        acc, dropped, med, nl = cluster_boot_edges(ys[r], preds[r], grps[r], PAIRS)
        cdraws[r] = acc
        info[r] = (dropped, med, nl)
        log(f"  {r}: {nl:,} lenders, median resampled n {med:,}, "
            f"{dropped} draws discarded for too few events")

    # iid bootstrap on the same predictions, paper's draw order
    idx = ec.boot_indices({r: len(ys[r]) for r in REGIMES}, B=B, seed=SEED, order=REGIMES)
    idraws = {}
    for r in REGIMES:
        a = {m: np.empty(B) for m in MODELS}
        for b in range(B):
            ib = idx[r][b]
            yb = ys[r][ib]
            for m in MODELS:
                a[m][b] = ec.auc_rank(yb, preds[r][m][ib])
        idraws[r] = a

    for ml, bm in PAIRS:
        rec = {"ml": ml, "benchmark": bm}
        eC, eI = {}, {}
        for r in REGIMES:
            pt = aucs[r][ml] - aucs[r][bm]
            c = cdraws[r][ml] - cdraws[r][bm]
            c = c[~np.isnan(c)]
            i = idraws[r][ml] - idraws[r][bm]
            eC[r], eI[r] = c, i
            lo_c, hi_c = ec.pct_ci(c)
            lo_i, hi_i = ec.pct_ci(i)
            rec.update({f"{r}_edge": pt,
                        f"{r}_iid_lo": lo_i, f"{r}_iid_hi": hi_i,
                        f"{r}_iid_width": hi_i - lo_i,
                        f"{r}_clu_lo": lo_c, f"{r}_clu_hi": hi_c,
                        f"{r}_clu_width": hi_c - lo_c,
                        f"{r}_width_ratio": (hi_c - lo_c) / (hi_i - lo_i)})
        k = min(len(eC["high"]), len(eC["low"]))
        dC = eC["high"][:k] - eC["low"][:k]
        dI = eI["high"] - eI["low"]
        lo_c, hi_c = ec.pct_ci(dC)
        lo_i, hi_i = ec.pct_ci(dI)
        rec.update({"hl_edge": rec["high_edge"] - rec["low_edge"],
                    "hl_iid_lo": lo_i, "hl_iid_hi": hi_i,
                    "hl_clu_lo": lo_c, "hl_clu_hi": hi_c,
                    "hl_width_ratio": (hi_c - lo_c) / (hi_i - lo_i)})
        crows.append(rec)
    cl = pd.DataFrame(crows)
    cl.to_csv(OUT / "phase7_inference_clustered.csv", index=False)

    for _, r_ in cl.iterrows():
        log(f"\n  {r_.ml.upper():4s}-{r_.benchmark}")
        for r in REGIMES:
            log(f"    {r:4s} edge {r_[f'{r}_edge']:+.4f}  "
                f"iid [{r_[f'{r}_iid_lo']:+.4f}, {r_[f'{r}_iid_hi']:+.4f}]  "
                f"clustered [{r_[f'{r}_clu_lo']:+.4f}, {r_[f'{r}_clu_hi']:+.4f}]  "
                f"width x{r_[f'{r}_width_ratio']:.2f}")
        log(f"    high-low {r_.hl_edge:+.4f}  "
            f"iid [{r_.hl_iid_lo:+.4f}, {r_.hl_iid_hi:+.4f}]  "
            f"clustered [{r_.hl_clu_lo:+.4f}, {r_.hl_clu_hi:+.4f}]  "
            f"width x{r_.hl_width_ratio:.2f}")

    # ---- bootstrap vs DeLong agreement check ----
    log(f"\n{'=' * 90}\ncheck: iid bootstrap CI vs DeLong CI (should be close)")
    for _, r_ in dl.iterrows():
        c = cl[(cl.ml == r_.ml) & (cl.benchmark == r_.benchmark)].iloc[0]
        for r in REGIMES:
            log(f"  {r_.ml.upper():4s}-{r_.benchmark:12s} {r:4s} "
                f"DeLong [{r_[f'{r}_ci_lo']:+.4f}, {r_[f'{r}_ci_hi']:+.4f}]  "
                f"boot [{c[f'{r}_iid_lo']:+.4f}, {c[f'{r}_iid_hi']:+.4f}]")

    log("\nwrote ext/output/phase7_inference_*")
    logf.close()


if __name__ == "__main__":
    main()
