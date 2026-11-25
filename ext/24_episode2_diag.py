"""Phase 3a: data quality for a second high-rate episode (approvals 2004 to 2008).

Diagnostics only. No modelling, no window chosen here. Reads the raw FOIA CSVs
with usecols so it needs about 1 GB rather than the 8 GB that 01_load_and_check.py
uses.

Checks, all by approval year and for the 2004-06 months:
  - InitialInterestRate missingness and percentiles
  - how many loans the paper's rate >= 3.25 filter would drop (that floor was
    built for the 2009-15 prime era, so it may mean something else here)
  - FixedorVariableInterestInd coverage
  - BusinessAge labels, and the share AGE_MAP in 03_models.py does not cover
  - ProcessingMethod codes, next to the 2009-15 and 2022-23 code mixes
  - LoanStatus codes, loans, defaults, default rate
  - full 36-month window check
  - lender id coverage (bankfdicnumber / bankname), needed for phase 4b

Writes ext/output/phase3_diag_*.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ext_common as ec

DATA = ec.ROOT / "data"
OUT = ec.OUT
WINDOW_MONTHS = 36
ASOF = pd.Timestamp("2026-06-30")

COLS = ["AsOfDate", "Program", "BankName", "BankFDICNumber", "GrossApproval",
        "SBAGuaranteedApproval", "ApprovalDate", "ProcessingMethod",
        "InitialInterestRate", "FixedorVariableInterestInd", "TermInMonths",
        "NaicsCode", "FranchiseCode", "ProjectState", "BusinessType", "BusinessAge",
        "LoanStatus", "ChargeOffDate", "GrossChargeOffAmount", "RevolverStatus",
        "JobsSupported", "CollateralInd"]


def load():
    frames = []
    for f in sorted(DATA.glob("*.csv")):
        nm = f.name.lower().replace("(", "").replace(")", "")
        if "7a" not in nm or "504" in nm:
            continue
        print(f"  loading {f.name} ...", flush=True)
        d = pd.read_csv(f, low_memory=False, encoding="latin-1", usecols=COLS)
        d.columns = d.columns.str.strip().str.lower()
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["approvaldate"] = pd.to_datetime(df["approvaldate"], errors="coerce")
    df["chargeoffdate"] = pd.to_datetime(df["chargeoffdate"], errors="coerce")
    df["approval_year"] = df["approvaldate"].dt.year
    df["approval_month"] = df["approvaldate"].dt.to_period("M").astype(str)
    df["loanstatus"] = df["loanstatus"].astype(str).str.replace(" ", "").str.upper()
    df = df[~df["loanstatus"].isin(["CANCLD", "COMMIT"])].copy()
    mo = (df["chargeoffdate"] - df["approvaldate"]).dt.days / 30.44
    df["default_3yr"] = (mo.notna() & (mo <= WINDOW_MONTHS)).astype(int)
    df["full_window"] = (df["approvaldate"] + pd.DateOffset(months=WINDOW_MONTHS)) <= ASOF
    df["rate"] = pd.to_numeric(df["initialinterestrate"], errors="coerce")
    df["rate_type"] = (df["fixedorvariableinterestind"].astype(str).str.strip()
                       .str.upper().str[0].map({"F": "fixed", "V": "variable"})
                       .fillna("unknown"))
    return df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ec.write_env("phase3_env.json")
    print("--- loading raw FOIA (subset of columns) ---")
    df = load()
    print(f"rows after dropping cancelled/committed: {len(df):,}")

    ERA = {"ep2_2004_2008": (2004, 2008), "paper_low_2009_2015": (2009, 2015),
           "paper_low_2020_2021": (2020, 2021), "paper_high_2022_2023": (2022, 2023)}

    def era_of(yr):
        for k, (a, b) in ERA.items():
            if a <= yr <= b:
                return k
        return "other"

    df["era"] = df["approval_year"].map(era_of)
    sub = df[df["approval_year"].between(2004, 2008)].copy()

    # ---- 1. rate coverage by year ----
    rows = []
    for yr, g in df[df["approval_year"].between(2004, 2024)].groupby("approval_year"):
        q = g["rate"].quantile([.01, .25, .5, .75, .99])
        rows.append({"approval_year": int(yr), "loans": len(g),
                     "rate_missing_pct": round(100 * g["rate"].isna().mean(), 2),
                     "rate_p1": q.loc[.01], "rate_p25": q.loc[.25], "rate_p50": q.loc[.5],
                     "rate_p75": q.loc[.75], "rate_p99": q.loc[.99],
                     "share_below_3_25_pct": round(100 * (g["rate"] < 3.25).mean(), 2),
                     "unknown_ratetype_pct": round(100 * (g["rate_type"] == "unknown").mean(), 2),
                     "variable_pct": round(100 * (g["rate_type"] == "variable").mean(), 2),
                     "full_window_pct": round(100 * g["full_window"].mean(), 1),
                     "defaults": int(g["default_3yr"].sum()),
                     "default_rate_pct": round(100 * g["default_3yr"].mean(), 2)})
    rate_tab = pd.DataFrame(rows)
    rate_tab.to_csv(OUT / "phase3_diag_by_year.csv", index=False)
    print("\n--- rate coverage, defaults and window by approval year ---")
    print(rate_tab.to_string(index=False))

    # ---- 2. monthly detail across the 2004-06 hiking cycle ----
    mon = (df[df["approvaldate"].between("2003-01-01", "2008-12-31")]
           .groupby("approval_month")
           .agg(loans=("rate", "size"), rate_missing_pct=("rate", lambda s: round(100 * s.isna().mean(), 2)),
                rate_med=("rate", "median"), variable_pct=("rate_type", lambda s: round(100 * (s == "variable").mean(), 1)),
                defaults=("default_3yr", "sum"),
                default_rate_pct=("default_3yr", lambda s: round(100 * s.mean(), 2))))
    mon.to_csv(OUT / "phase3_diag_by_month.csv")
    print("\n--- monthly, 2003 to 2008 (first and last 12 shown) ---")
    print(pd.concat([mon.head(12), mon.tail(12)]).to_string())

    # ---- 3. business age labels ----
    lab = (df[df["approval_year"].between(2004, 2024)]
           .assign(mapped=lambda d: d["businessage"].astype(str).str.strip().isin(ec.AGE_MAP))
           .groupby("approval_year")
           .agg(loans=("mapped", "size"),
                unmapped_pct=("mapped", lambda s: round(100 * (~s).mean(), 2))))
    lab.to_csv(OUT / "phase3_diag_businessage_by_year.csv")
    print("\n--- share of BusinessAge labels AGE_MAP does not cover ---")
    print(lab.to_string())
    bl = (sub["businessage"].astype(str).str.strip().value_counts(dropna=False)
          .rename_axis("label").reset_index(name="loans_2004_2008"))
    bl["in_AGE_MAP"] = bl["label"].isin(ec.AGE_MAP)
    bl.to_csv(OUT / "phase3_diag_businessage_labels.csv", index=False)
    print("\n--- BusinessAge labels present 2004 to 2008 ---")
    print(bl.to_string(index=False))

    # ---- 4. processing method and program by era ----
    for col in ["processingmethod", "program", "loanstatus"]:
        t = pd.crosstab(df[col].astype(str).str.strip(), df["era"])
        t = t[[c for c in ERA if c in t.columns]]
        t = t[t.sum(axis=1) > 0].sort_values("ep2_2004_2008", ascending=False)
        t.to_csv(OUT / f"phase3_diag_{col}_by_era.csv")
        print(f"\n--- {col} by era (counts) ---")
        print(t.head(20).to_string())

    # ---- 5. lender id coverage (for phase 4b) ----
    fd = df["bankfdicnumber"]
    has_fdic = fd.notna() & (fd.astype(str).str.strip() != "") & (fd.astype(str).str.strip() != "nan")
    nm = df["bankname"]
    has_name = nm.notna() & (nm.astype(str).str.strip() != "")
    lend = (df.assign(has_fdic=has_fdic, has_name=has_name)
            .groupby("era")
            .agg(loans=("has_fdic", "size"),
                 fdic_pct=("has_fdic", lambda s: round(100 * s.mean(), 2)),
                 name_pct=("has_name", lambda s: round(100 * s.mean(), 2))))
    lend["neither_pct"] = (df.assign(n=~(has_fdic | has_name))
                           .groupby("era")["n"].mean().mul(100).round(2))
    lend = lend.loc[[e for e in ERA if e in lend.index]]
    lend.to_csv(OUT / "phase3_diag_lender_coverage.csv")
    print("\n--- lender id coverage by era ---")
    print(lend.to_string())
    for e in ["paper_low_2009_2015", "paper_low_2020_2021", "paper_high_2022_2023"]:
        g = df[df["era"] == e]
        lid = np.where(has_fdic[g.index], fd[g.index].astype(str).str.strip(),
                       "NAME:" + nm[g.index].astype(str).str.strip().str.upper())
        print(f"  {e}: {pd.Series(lid).nunique():,} distinct lenders over {len(g):,} loans")

    # ---- 6. what the paper's filters would drop in 2004-2008 ----
    s = sub.copy()
    s["gross"] = pd.to_numeric(s["grossapproval"].astype(str).str.replace(r"[$,]", "", regex=True),
                               errors="coerce")
    s["guar"] = pd.to_numeric(s["sbaguaranteedapproval"].astype(str).str.replace(r"[$,]", "", regex=True),
                              errors="coerce")
    s["term"] = pd.to_numeric(s["terminmonths"], errors="coerce")
    s["jobs"] = pd.to_numeric(s["jobssupported"], errors="coerce")
    need = pd.DataFrame({"log_loan_amt": np.log(s["gross"]), "guar_share": s["guar"] / s["gross"],
                         "rate": s["rate"], "term": s["term"], "jobs": s["jobs"]})
    need = need.replace([np.inf, -np.inf], np.nan)
    miss = need.isna().any(axis=1)
    unk = s["rate_type"] == "unknown"
    bad = (need["rate"] < 3.25) | (need["term"] <= 0)
    steps = pd.DataFrame([
        {"step": "approved 2004-2008, not cancelled/committed", "loans": len(s),
         "defaults": int(s["default_3yr"].sum())},
        {"step": "drop unknown fixed/variable", "loans": int((~unk).sum()),
         "defaults": int(s.loc[~unk, "default_3yr"].sum())},
        {"step": "drop missing numeric features", "loans": int((~unk & ~miss).sum()),
         "defaults": int(s.loc[~unk & ~miss, "default_3yr"].sum())},
        {"step": "drop rate<3.25 or term<=0", "loans": int((~unk & ~miss & ~bad).sum()),
         "defaults": int(s.loc[~unk & ~miss & ~bad, "default_3yr"].sum())},
    ])
    steps["default_rate_pct"] = (100 * steps["defaults"] / steps["loans"]).round(2)
    steps.to_csv(OUT / "phase3_diag_filter_funnel.csv", index=False)
    print("\n--- what the paper's filters leave in 2004 to 2008 ---")
    print(steps.to_string(index=False))

    # same funnel per candidate window
    cand = {"2004-07..2006-06": ("2004-07-01", "2006-06-30"),
            "2005-01..2006-12": ("2005-01-01", "2006-12-31"),
            "2005-07..2007-06": ("2005-07-01", "2007-06-30"),
            "2006-01..2007-06": ("2006-01-01", "2007-06-30"),
            "2004-07..2007-08": ("2004-07-01", "2007-08-31")}
    rows = []
    keep = ~unk & ~miss & ~bad
    for k, (a, b) in cand.items():
        m = keep & s["approvaldate"].between(a, b)
        g = s[m]
        rows.append({"window": k, "loans": int(m.sum()), "defaults": int(g["default_3yr"].sum()),
                     "default_rate_pct": round(100 * g["default_3yr"].mean(), 2) if len(g) else np.nan,
                     "median_rate": round(float(g["rate"].median()), 2) if len(g) else np.nan,
                     "variable_pct": round(100 * (g["rate_type"] == "variable").mean(), 1) if len(g) else np.nan,
                     "full_window_pct": round(100 * g["full_window"].mean(), 1) if len(g) else np.nan})
    cw = pd.DataFrame(rows)
    cw.to_csv(OUT / "phase3_diag_candidate_windows.csv", index=False)
    print("\n--- candidate windows, after the paper's filters ---")
    print(cw.to_string(index=False))
    print("\n(for reference, paper high window Mar 2022 to Jun 2023 has 63,858 loans "
          "and the model sample keeps 44,270 train + 18,973 test)")

    print("\nwrote ext/output/phase3_diag_*.csv")


if __name__ == "__main__":
    main()
