"""Phase 5e: bootstrap CIs for the PR-AUC gaps.

Phase 5 reported PR-AUC point estimates with no uncertainty, and RESULTS then
recommended the paper lead with PR-AUC. The ext/ audit flagged that a headline
recommendation should carry inference. This bootstraps the PR-AUC differences
with the paper's own 1,000 draws (`ec.boot_indices`, seed 42), so they are
paired the same way every other edge in this project is.

PR-AUC is invariant to Platt scaling, which is a monotone transform, so the raw
stored predictions give the same figures as the calibrated ones. The
reproduction check against `phase5_metrics.csv` asserts exactly that before
anything is bootstrapped.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ext_common as ec  # noqa: E402

KEY = {"probit": "B0_probit", "flex_probit": "B1_flex_probit",
       "l2_logit": "B3_l2_logit", "rf": "rf", "xgb": "xgb"}


def main():
    with open(ec.OUT / "phase1_preds.pkl", "rb") as f:
        P = pickle.load(f)["preds"]
    yv = {r: np.asarray(P[r]["y"], dtype=int) for r in ("high", "low")}
    print("test sets:", {r: (len(yv[r]), int(yv[r].sum())) for r in yv})

    m = pd.read_csv(ec.OUT / "phase5_metrics.csv")
    m = m[m["calibration"] == "platt"].set_index(["regime", "model"])
    print("\nreproduction check against phase5_metrics.csv (platt):")
    bad = 0
    for r in ("high", "low"):
        for mod in ("probit", "flex_probit", "rf", "xgb"):
            p = np.asarray(P[r][KEY[mod]], dtype=float)
            g_pr, w_pr = average_precision_score(yv[r], p), m.loc[(r, mod), "pr_auc"]
            g_au, w_au = roc_auc_score(yv[r], p), m.loc[(r, mod), "auc"]
            ok = abs(g_pr - w_pr) < 1e-9 and abs(g_au - w_au) < 1e-9
            bad += (not ok)
            print(f"  {r:4s} {mod:12s} PR {g_pr:.6f} vs {w_pr:.6f} | "
                  f"AUC {g_au:.6f} vs {w_au:.6f}  {'OK' if ok else 'MISMATCH'}")
    assert bad == 0, "stored predictions do not reproduce phase 5"

    bidx = ec.boot_indices({r: len(yv[r]) for r in ("high", "low")}, B=1000, seed=42)

    print("\nPR-AUC differences, 1,000 paired draws, seed 42 (the paper's own draws):")
    rows = []
    for r in ("high", "low"):
        for ml in ("rf", "xgb"):
            for bm in ("probit", "flex_probit"):
                pa = np.asarray(P[r][KEY[ml]], dtype=float)
                pb = np.asarray(P[r][KEY[bm]], dtype=float)
                base = average_precision_score(yv[r], pb)
                est = average_precision_score(yv[r], pa) - base
                dd = np.array([average_precision_score(yv[r][ix], pa[ix])
                               - average_precision_score(yv[r][ix], pb[ix])
                               for ix in bidx[r]])
                lo, hi = ec.pct_ci(dd)
                rows.append(dict(regime=r, ml=ml, benchmark=bm, pr_auc_base=base,
                                 d_pr_auc=est, ci_lo=lo, ci_hi=hi,
                                 rel_pct=100 * est / base,
                                 share_le_0=float((dd <= 0).mean())))
                print(f"  {r:4s} {ml:4s} - {bm:12s} {est:+.4f} [{lo:+.4f}, {hi:+.4f}] "
                      f"({100 * est / base:+.1f}% rel)  "
                      f"share<=0 {rows[-1]['share_le_0']:.3f}")

    out = pd.DataFrame(rows)
    out.to_csv(ec.OUT / "phase5_prauc_ci.csv", index=False)

    print("\nthe comparison that matters: same contrast, AUC against PR-AUC")
    a = pd.read_csv(ec.OUT / "phase1_edges.csv")
    for r in ("high", "low"):
        for ml in ("rf", "xgb"):
            pr = out.query("regime == @r and ml == @ml and benchmark == 'flex_probit'").iloc[0]
            print(f"  {r:4s} {ml:4s} - flex_probit   "
                  f"PR-AUC {pr.d_pr_auc:+.4f} [{pr.ci_lo:+.4f}, {pr.ci_hi:+.4f}]"
                  f"{'  excludes 0' if pr.ci_lo > 0 else ''}")

    print("\nwrote ext/output/phase5_prauc_ci.csv")


if __name__ == "__main__":
    main()
