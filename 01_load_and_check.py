"""
ECON 675 Midterm - Step 1: Load SBA 7(a) FOIA data + first diagnostics
-----------------------------------------------------------------------
What this does:
  1. Loads every 7(a) FOIA CSV in DATA_DIR and stacks them
  2. Keeps loans approved 2004-2024
  3. Tags rate regime (high / low / other) and fixed vs variable
  4. Builds the 3-year default flag (charge-off within 36 months of approval)
  5. Prints the diagnostics we need for the Data section:
       - all columns + LoanStatus codes (to see the status codes)
       - InitialInterestRate missingness by year
       - loans / defaults / default rate by regime x fixed/variable
       - whether the high-rate cohort has a full 3-year window yet
  6. Drops cancelled/committed loans + unknown rate type
  7. Saves sba7a_clean.csv for step 2

Setup (once):  pip install pandas pyarrow
Run:           python 01_load_and_check.py
"""

from pathlib import Path
import pandas as pd

# ---------- 1. SETTINGS: edit these ----------
DATA_DIR = Path("data")              # folder with the downloaded foia-7a-*.csv files
OUT_FILE = Path("sba7a_clean.parquet")
START, END = "2004-01-01", "2024-12-31"
WINDOW_MONTHS = 36                    # 3-year default window

HIGH = [("2022-03-01", "2023-06-30")]  # Fed hiking cycle; ends Jun 2023 so every loan has a full 36-mo window by the 2026-06-30 data date
LOW = [("2009-01-01", "2015-12-31"), ("2020-01-01", "2021-12-31")]  # near-zero rates

# ---------- 2. LOAD ----------
all_csvs = sorted(DATA_DIR.glob("*.csv"))
# keep 7(a) files, skip 504 files (different program, different columns)
files = [f for f in all_csvs
         if ("7a" in f.name.lower().replace("(", "").replace(")", "")) and "504" not in f.name]
if not files:
    print(f"Files in {DATA_DIR.resolve()}:")
    for f in DATA_DIR.iterdir():
        print("  ", f.name)
    raise SystemExit("No 7(a) CSVs found. Make sure the files are unzipped .csv files in this folder.")

frames = []
for f in files:
    print(f"Loading {f.name} ...")
    d = pd.read_csv(f, low_memory=False, encoding="latin-1")
    d.columns = d.columns.str.strip().str.lower()   # column names vary a bit across files
    frames.append(d)
df = pd.concat(frames, ignore_index=True)
print(f"\nRaw rows: {len(df):,}")
print("\nColumns:\n", list(df.columns))

def pick(*names):
    """Return the first column name that exists (SBA renames fields sometimes)."""
    for n in names:
        if n in df.columns:
            return n
    return None

c_appr   = pick("approvaldate")
c_chgoff = pick("chargeoffdate")
c_status = pick("loanstatus")
c_rate   = pick("initialinterestrate")
c_fixvar = pick("fixedorvariableinterestind", "fixedorvariableinterestrate", "fixedorvariable")
c_asof   = pick("asofdate")

for need, col in [("approvaldate", c_appr), ("chargeoffdate", c_chgoff), ("loanstatus", c_status)]:
    if col is None:
        raise SystemExit(f"Missing required column: {need}. Check the column list above.")

# ---------- 3. DATES + SAMPLE ----------
df[c_appr] = pd.to_datetime(df[c_appr], errors="coerce")
df[c_chgoff] = pd.to_datetime(df[c_chgoff], errors="coerce")
df = df[df[c_appr].between(START, END)].copy()
df["approval_year"] = df[c_appr].dt.year
print(f"Rows approved {START[:4]}-{END[:4]}: {len(df):,}")

# Drop loans that never became real loans (cancelled / committed but not disbursed)
df[c_status] = df[c_status].astype(str).str.replace(" ", "").str.upper()
before = len(df)
df = df[~df[c_status].isin(["CANCLD", "COMMIT"])].copy()
print(f"Dropped {before - len(df):,} cancelled/committed loans -> {len(df):,} rows")

# ---------- 4. REGIME + FIXED/VARIABLE ----------
def in_windows(s, windows):
    mask = pd.Series(False, index=s.index)
    for a, b in windows:
        mask |= s.between(a, b)
    return mask

df["regime"] = "other"
df.loc[in_windows(df[c_appr], LOW), "regime"] = "low"
df.loc[in_windows(df[c_appr], HIGH), "regime"] = "high"
df["high_rate"] = (df["regime"] == "high").astype(int)

if c_fixvar:
    df["rate_type"] = df[c_fixvar].astype(str).str.strip().str.upper().str[0].map(
        {"F": "fixed", "V": "variable"}).fillna("unknown")
else:
    df["rate_type"] = "unknown"
    print("\n!! No fixed/variable column found - check column list")

# ---------- 5. 3-YEAR DEFAULT FLAG ----------
months_to_co = (df[c_chgoff] - df[c_appr]).dt.days / 30.44
df["default_3yr"] = (months_to_co.notna() & (months_to_co <= WINDOW_MONTHS)).astype(int)

# Do we observe the full 36 months for every loan yet?
asof = pd.to_datetime(df[c_asof], errors="coerce").max() if c_asof else pd.NaT
if pd.isna(asof):
    asof = df[c_chgoff].max()
    print(f"\n(No AsOfDate column - using latest charge-off date as proxy: {asof.date()})")
df["full_window"] = (df[c_appr] + pd.DateOffset(months=WINDOW_MONTHS)) <= asof

# ---------- 6. DIAGNOSTICS ----------
print("\n" + "=" * 60)
print(f"Data as of: {asof.date()}")

print("\n--- LoanStatus codes ---")
print(df[c_status].value_counts(dropna=False).to_string())

if c_rate:
    df[c_rate] = pd.to_numeric(df[c_rate], errors="coerce")
    miss = df.groupby("approval_year")[c_rate].apply(lambda s: s.isna().mean() * 100).round(1)
    print("\n--- InitialInterestRate % missing by approval year ---")
    print(miss.to_string())
else:
    print("\n!! No InitialInterestRate column found")

unk = (df["regime"] != "other") & (df["rate_type"] == "unknown")
print(f"\nDropping {unk.sum():,} regime-sample loans with unknown fixed/variable type")
df = df[~unk].copy()

print("\n--- Loans / defaults by regime x rate type ---")
tab = (df[df["regime"] != "other"]
       .groupby(["regime", "rate_type"])
       .agg(loans=("default_3yr", "size"),
            defaults=("default_3yr", "sum"),
            default_rate_pct=("default_3yr", lambda s: round(s.mean() * 100, 2)),
            pct_full_window=("full_window", lambda s: round(s.mean() * 100, 1))))
print(tab.to_string())

hi = df[df["regime"] == "high"]
print(f"\n--- High-rate cohort window check ---")
print(f"High-rate loans with full 36-month window: {hi['full_window'].sum():,} of {len(hi):,}")
print(f"Defaults in high-rate cohort: {hi['default_3yr'].sum():,}")
if hi["full_window"].mean() < 1:
    print("!! Some high-rate loans are still inside their 3-year window -> "
          "defaults there are undercounted. Flag this in the Data section.")

# ---------- 7. SAVE ----------
OUT_FILE = OUT_FILE.with_suffix(".csv")   # pyarrow has no Windows ARM build, so CSV it is
df.to_csv(OUT_FILE, index=False)
print(f"\nSaved {len(df):,} rows -> {OUT_FILE}")
