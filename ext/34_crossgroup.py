"""Phase 3-alt cross-group edge differences, as a reproducible table.

RESULTS.md reports 12 differences between the phase 3-alt groups' edges
(ep2004 minus low, ep2022 minus low, ep2004 minus ep2022). They were worked
out by hand from `phase3alt_edges.csv`, which the ext/ audit flagged: a
headline claim in a publication package should not rest on arithmetic with
no script. This reproduces them and writes the table.

Method, as disclosed in RESULTS.md: the three groups have disjoint test sets,
so the two edges in a difference are independent and their variances add. The
SE of each edge is recovered from its percentile-bootstrap CI width under a
normal approximation, se = (hi - lo) / (2 * 1.959964). This is an
approximation, not a paired bootstrap, and is labelled as such everywhere it
appears.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ext_common as ec  # noqa: E402

Z = 1.959964
PAIRS = [("ep2004", "low"), ("ep2022", "low"), ("ep2004", "ep2022")]


def main():
    ed = pd.read_csv(ec.OUT / "phase3alt_edges.csv")
    w = ed[ed["table"] == "within"].set_index(["group", "ml", "benchmark"])

    se = (w["ci_hi"] - w["ci_lo"]) / (2 * Z)

    rows = []
    for ml in ("rf", "xgb"):
        for bm in ("probit", "flex_probit"):
            for a, b in PAIRS:
                ea, eb = w.loc[(a, ml, bm), "edge"], w.loc[(b, ml, bm), "edge"]
                sa, sb = se.loc[(a, ml, bm)], se.loc[(b, ml, bm)]
                d = ea - eb
                s = float(np.hypot(sa, sb))
                rows.append({
                    "ml": ml, "benchmark": bm, "group_a": a, "group_b": b,
                    "edge_a": ea, "edge_b": eb, "se_a": sa, "se_b": sb,
                    "diff": d, "se_diff": s,
                    "ci_lo": d - Z * s, "ci_hi": d + Z * s, "z": d / s,
                    "excludes_zero": bool(abs(d) > Z * s),
                    "method": "normal approx from bootstrap CI widths, variances added",
                })
    out = pd.DataFrame(rows)
    out.to_csv(ec.OUT / "phase3alt_crossgroup.csv", index=False)

    print("phase 3-alt cross-group edge differences")
    print("NOT a paired bootstrap: normal approximation, test sets disjoint\n")
    for r in out.itertuples():
        star = "  *" if r.excludes_zero else ""
        print("  %-4s - %-12s  %-7s minus %-7s  %+0.4f [%+0.4f, %+0.4f]  z=%+0.2f%s"
              % (r.ml, r.benchmark, r.group_a, r.group_b,
                 r.diff, r.ci_lo, r.ci_hi, r.z, star))

    print("\nwrote ext/output/phase3alt_crossgroup.csv")
    print("\nNote on the one marginal cell: xgb - flex_probit, ep2022 minus low has a")
    print("lower bound of %+0.5f, which is not a result to lean on."
          % out.query("ml=='xgb' and benchmark=='flex_probit' and group_a=='ep2022'")
               ["ci_lo"].iloc[0])


if __name__ == "__main__":
    main()
