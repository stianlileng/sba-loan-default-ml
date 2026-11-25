"""Phase 5c: redo the dollar table in real (CPI-deflated) terms.

Same logic as 12_dollars.py, but loan amounts and charge-offs are deflated to
June 2026 dollars with CPIAUCNS (monthly, not seasonally adjusted, from FRED).

Two deflator conventions, both reported:
  co_month   - charge-offs deflated at their charge-off month (the default;
               a 2012 charge-off and a 2024 charge-off are not the same money)
  appr_month - both amounts deflated at the approval month (simpler, and the
               convention the nominal table implicitly uses)

The nominal table is recomputed here too, so the real-versus-nominal difference
is visible in one place rather than across two scripts.

CPI data is read from data_ext/fred/CPIAUCNS.csv, downloaded with Stian's OK.

Writes ext/output/phase5c_*.csv.
"""
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ext_common as ec

warnings.filterwarnings("ignore")

CPI_FILE = ec.ROOT / "data_ext" / "fred" / "CPIAUCNS.csv"
BASE = "2026-06"
FRACS = [0.05, 0.10]
B = 1000
SEED = 42
OUT = ec.OUT


def load_cpi():
    cpi = pd.read_csv(CPI_FILE)
    cpi.columns = [c.strip().lower() for c in cpi.columns]
    datecol = [c for c in cpi.columns if "date" in c][0]
    valcol = [c for c in cpi.columns if c != datecol][0]
    cpi[datecol] = pd.to_datetime(cpi[datecol])
    cpi["month"] = cpi[datecol].dt.to_period("M")
    cpi = cpi[["month", valcol]].rename(columns={valcol: "cpi"}).dropna()
    cpi["cpi"] = pd.to_numeric(cpi["cpi"], errors="coerce")
    cpi = cpi.dropna().set_index("month")["cpi"]
    base = cpi.loc[pd.Period(BASE, "M")]
    print(f"CPI loaded: {cpi.index.min()} to {cpi.index.max()} | base {BASE} = {base:.3f}")
    return cpi, float(base)


def money(s):
    return pd.to_numeric(s.astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")


def avoided_table(y, amt, loss, preds, models, frac):
    """Per $100M lent, declining the model's riskiest frac of loans."""
    k = int(round(frac * len(y)))
    rows = {}
    scale = 1e8 / amt.sum()
    for m in models:
        top = np.argsort(-preds[m], kind="stable")[:k]
        rows[m] = {
            "defaults_caught_pct": 100 * y[top].sum() / y.sum(),
            "loss_avoided_per100M": loss[top].sum() * scale,
            "loss_avoided_pct": 100 * loss[top].sum() / loss.sum() if loss.sum() else np.nan,
            "good_declined_per100M": amt[top][y[top] == 0].sum() * scale,
        }
    return rows


def avoided(p, loss, amt, frac):
    k = int(round(frac * len(p)))
    top = np.argpartition(-p, k)[:k]
    return loss[top].sum() / amt.sum() * 1e5          # $k per $100M


def main():
    logf = open(OUT / "phase5c_run.log", "w")

    def log(s=""):
        print(s, flush=True)
        logf.write(str(s) + "\n")
        logf.flush()

    ec.write_env("phase5c_env.json")
    cpi, base = load_cpi()

    log("--- rebuild and verify against frozen split ---")
    X, y, meta = ec.build_frame()
    ec.verify_against_frozen(X, y, meta)

    with open(ec.ROOT / "optionB_tuned_results.pkl", "rb") as f:
        tuned = pickle.load(f)["results"]
    models = ["probit", "rf", "xgb"]

    rows, summ = [], []
    data = {}
    for r in ["high", "low"]:
        idx = tuned[r]["y"].index
        m = meta.loc[idx]
        yv = np.asarray(tuned[r]["y"])
        amt_nom = money(m["grossapproval"]).to_numpy(dtype=float)
        co_nom = money(m["grosschargeoffamount"]).fillna(0).to_numpy(dtype=float)
        loss_nom = np.where(yv == 1, co_nom, 0.0)

        appr_m = pd.to_datetime(m["approvaldate"]).dt.to_period("M")
        co_m = pd.to_datetime(m["chargeoffdate"]).dt.to_period("M")
        d_appr = appr_m.map(cpi).to_numpy(dtype=float)
        d_co = co_m.map(cpi).to_numpy(dtype=float)
        # loans with no charge-off month fall back to the approval deflator
        d_co = np.where(np.isnan(d_co), d_appr, d_co)
        miss = int(np.isnan(d_appr).sum())
        if miss:
            log(f"  WARNING {r}: {miss} loans have no CPI for their approval month")

        amt_real = amt_nom * base / d_appr
        loss_real_co = loss_nom * base / d_co
        loss_real_appr = loss_nom * base / d_appr

        log(f"\n{r}: {len(yv):,} test loans, {int(yv.sum()):,} defaults")
        log(f"  lent  nominal ${amt_nom.sum() / 1e9:.3f}B | real(2026-06) "
            f"${amt_real.sum() / 1e9:.3f}B  (x{amt_real.sum() / amt_nom.sum():.3f})")
        log(f"  3yr charge-offs nominal ${loss_nom.sum() / 1e6:.2f}M | "
            f"real@co ${loss_real_co.sum() / 1e6:.2f}M | "
            f"real@appr ${loss_real_appr.sum() / 1e6:.2f}M")
        summ.append({"regime": r, "test_loans": len(yv), "defaults": int(yv.sum()),
                     "lent_nominal_B": amt_nom.sum() / 1e9, "lent_real_B": amt_real.sum() / 1e9,
                     "chargeoff_nominal_M": loss_nom.sum() / 1e6,
                     "chargeoff_real_co_M": loss_real_co.sum() / 1e6,
                     "chargeoff_real_appr_M": loss_real_appr.sum() / 1e6})

        preds = {k: np.asarray(tuned[r][k]) for k in models}
        data[r] = {"y": yv, "preds": preds,
                   "nominal": (amt_nom, loss_nom),
                   "real_co": (amt_real, loss_real_co),
                   "real_appr": (amt_real, loss_real_appr)}

        for basis in ["nominal", "real_co", "real_appr"]:
            amt, loss = data[r][basis]
            for frac in FRACS:
                tab = avoided_table(yv, amt, loss, preds, models, frac)
                for mdl, v in tab.items():
                    rows.append({"regime": r, "basis": basis,
                                 "decline": f"{int(frac * 100)}%", "model": mdl, **v})

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "phase5c_dollars_by_model.csv", index=False)
    pd.DataFrame(summ).to_csv(OUT / "phase5c_totals.csv", index=False)
    pd.set_option("display.width", 220)
    log("\n--- dollar table, nominal vs real ---")
    log(res.round(3).to_string(index=False))

    # ---- paired bootstrap on ML minus Probit loss avoided ----
    log(f"\n--- paired bootstrap, ML minus Probit loss avoided ($k per $100M), B={B} ---")
    brows = []
    for basis in ["nominal", "real_co", "real_appr"]:
        rng = np.random.default_rng(SEED)
        boot = {(r, f, k): [] for r in data for f in FRACS for k in ["rf", "xgb"]}
        for b in range(B):
            for r in ["high", "low"]:
                amt, loss = data[r][basis]
                n = len(amt)
                ib = rng.integers(0, n, n)
                a, l = amt[ib], loss[ib]
                for f in FRACS:
                    bperf = avoided(data[r]["preds"]["probit"][ib], l, a, f)
                    for k in ["rf", "xgb"]:
                        boot[(r, f, k)].append(avoided(data[r]["preds"][k][ib], l, a, f) - bperf)
        for k in ["rf", "xgb"]:
            for f in FRACS:
                pt, arr = {}, {}
                for r in ["high", "low"]:
                    amt, loss = data[r][basis]
                    pt[r] = (avoided(data[r]["preds"][k], loss, amt, f)
                             - avoided(data[r]["preds"]["probit"], loss, amt, f))
                    arr[r] = np.array(boot[(r, f, k)])
                pt["high-low"] = pt["high"] - pt["low"]
                arr["high-low"] = arr["high"] - arr["low"]
                for lab in ["high", "low", "high-low"]:
                    lo, hi = ec.pct_ci(arr[lab])
                    brows.append({"basis": basis, "ml": k, "decline": f"{int(f * 100)}%",
                                  "contrast": lab, "diff_k_per_100M": pt[lab],
                                  "ci_lo": lo, "ci_hi": hi,
                                  "share_le_0": float((arr[lab] <= 0).mean())})
                    log(f"  {basis:10s} {k.upper():3s} {int(f * 100):>2d}% {lab:8s} "
                        f"{pt[lab]:+7.1f}k [{lo:+7.1f}, {hi:+7.1f}]  "
                        f"share<=0 {(arr[lab] <= 0).mean():.3f}")
    pd.DataFrame(brows).to_csv(OUT / "phase5c_bootstrap.csv", index=False)
    log("\nwrote ext/output/phase5c_*")
    logf.close()


if __name__ == "__main__":
    main()
