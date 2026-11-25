from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IN_FILE = Path("sba7a_clean.csv")
OUT = Path("output"); OUT.mkdir(exist_ok=True)
HIGH_START, HIGH_END = "2022-03-01", "2023-06-30"
COLORS = {"low": "#2a78b5", "high": "#d1495b"}

# ---------- LOAD ----------
print("Loading clean data ...")
df = pd.read_csv(IN_FILE, low_memory=False, parse_dates=["approvaldate", "chargeoffdate"])

def num(col):
    return pd.to_numeric(df[col].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")

df["loan_amt"] = num("grossapproval")
df["guar_amt"] = num("sbaguaranteedapproval")
df["rate"] = num("initialinterestrate")
df["term"] = num("terminmonths")
df["jobs"] = num("jobssupported")
df["guar_share"] = df["guar_amt"] / df["loan_amt"]
df["loan_per_job"] = np.where(df["jobs"] > 0, df["loan_amt"] / df["jobs"], np.nan)

# Business age: same exact-label AGE_MAP as 03_models.py
# (SBA used two labeling systems: 2009-15 detailed, 2020+ simple)
AGE_MAP = {
    "Startup, Loan Funds will Open Business": "startup",
    "New, Less than 1 Year old":              "young",
    "New Business or 2 years or less":        "young",
    "Existing, 5 or more years":              "established",
    "Less than 5 years old but at least 4":   "established",
    "Less than 4 years old but at least 3":   "established",
    "Less than 3 years old but at least 2":   "established",
    "Existing or more than 2 years old":      "established",
    "Change of Ownership":                    "established",
}
df["business_age"] = df["businessage"].astype(str).str.strip().map(AGE_MAP).fillna("unanswered")

# Pure startup = the only label used in BOTH schemes -> comparable across regimes
df["startup"] = (df["business_age"] == "startup").astype(float)
df.loc[df["business_age"] == "unanswered", "startup"] = np.nan

df["corporation"] = (df["businesstype"].astype(str).str.upper().str.strip() == "CORPORATION").astype(float)
df["franchise"] = df["franchisecode"].notna().astype(float)
df["collateral"] = (df["collateralind"].astype(str).str.upper().str.strip() == "Y").astype(float)
df["sold_secondary"] = (df["soldsecmrktind"].astype(str).str.upper().str.strip() == "Y").astype(float)
rv = df["revolverstatus"].astype(str).str.strip().str.upper()
df["revolver"] = rv.map({"1": 1.0, "1.0": 1.0, "Y": 1.0, "REVOLVER": 1.0,
                         "0": 0.0, "0.0": 0.0, "N": 0.0, "TERM": 0.0})
print("revolverstatus raw values:", rv.value_counts().head(6).to_dict())
df["naics2"] = df["naicscode"].astype(str).str[:2]

reg = df[df["regime"].isin(["low", "high"])].copy()

# Check: is business age actually reported in every year? (if early years are mostly
# "unanswered", the startup comparison across regimes is apples vs oranges)
ba_miss = (reg.assign(missing=reg["startup"].isna())
           .groupby("approval_year")["missing"].mean() * 100).round(1)
ba_miss.to_csv(OUT / "check_businessage_missing_by_year.csv")
print("\n--- Business age % unanswered/missing by year (regime sample) ---")
print(ba_miss.to_string())
print(f"Regime sample: {len(reg):,} loans")

VARS = {
    "loan_amt": "Loan amount ($)",
    "guar_share": "SBA guaranteed share",
    "rate": "Initial interest rate (%)",
    "jobs": "Jobs supported",
    "loan_per_job": "Loan per job ($)",
    "startup": "Startup (loan funds open business)",   # was "Startup / new business (<=2 yrs)",
    "corporation": "Corporation",
    "franchise": "Franchise",
    "collateral": "Collateral pledged",
    "sold_secondary": "Sold on secondary market",
    "revolver": "Revolving line",
    "default_3yr": "Default within 3 yrs",
}

# ---------- TABLE 1: defaults ----------
t1 = (reg.groupby(["regime", "rate_type"])
      .agg(loans=("default_3yr", "size"), defaults=("default_3yr", "sum"),
           default_rate_pct=("default_3yr", lambda s: round(s.mean() * 100, 2))))
t1.to_csv(OUT / "table1_defaults.csv")
print("\n--- Table 1: defaults ---\n", t1.to_string())
n_bad = (reg["rate"] < 1).sum()
print(f"Loans with initial rate < 1% (likely data errors): {n_bad:,}")

# ---------- TABLE 2: descriptives ----------
t2 = reg.groupby(["regime", "rate_type"])[list(VARS)].mean().T
t2.index = [VARS[v] for v in t2.index]
t2.round(3).to_csv(OUT / "table2_descriptives.csv")
print("\n--- Table 2: means by regime x rate type ---\n", t2.round(3).to_string())

# ---------- TABLE 3: composition shift (Gan's selection check) ----------
# Standardized mean difference = (mean_high - mean_low) / pooled SD.
# With 400k+ loans every t-test is "significant", so SMD is the better yardstick:
# |SMD| < 0.1 = negligible, 0.1-0.25 = modest, > 0.25 = meaningful shift.
rows = []
for rt in ["fixed", "variable", "all"]:
    sub = reg if rt == "all" else reg[reg["rate_type"] == rt]
    for v, label in VARS.items():
        if v == "default_3yr":
            continue
        hi = sub.loc[sub["regime"] == "high", v].dropna()
        lo = sub.loc[sub["regime"] == "low", v].dropna()
        sd = np.sqrt((hi.var() + lo.var()) / 2)
        smd = (hi.mean() - lo.mean()) / sd if sd > 0 else np.nan
        rows.append({"rate_type": rt, "variable": label, "mean_low": lo.mean(),
                     "mean_high": hi.mean(), "smd": smd,
                     "flag": "n/a" if pd.isna(smd) else ("" if abs(smd) < 0.1 else ("modest" if abs(smd) < 0.25 else "MEANINGFUL"))})
t3 = pd.DataFrame(rows)
t3.round(3).to_csv(OUT / "table3_composition.csv", index=False)
print("\n--- Table 3: composition shift, all loans (SMD) ---")
print(t3[t3["rate_type"] == "all"].round(3).to_string(index=False))

t3b = (pd.crosstab(reg["naics2"], reg["regime"], normalize="columns") * 100).round(2)
t3b["diff_pp"] = (t3b["high"] - t3b["low"]).round(2)
t3b = t3b.sort_values("diff_pp", key=abs, ascending=False)
t3b.to_csv(OUT / "table3b_industry.csv")
print("\n--- Table 3b: biggest industry share shifts (NAICS 2-digit, pp) ---")
print(t3b.head(8).to_string())

# ---------- FIG 1: loan size vs rate ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, rt in zip(axes, ["fixed", "variable"]):
    for r in ["low", "high"]:
        s = reg[(reg["rate_type"] == rt) & (reg["regime"] == r) & (reg["rate"] >= 1)].dropna(subset=["rate", "loan_amt"])  # rates <1% = data errors
        s = s.sample(min(len(s), 15000), random_state=1)
        ax.scatter(s["rate"], s["loan_amt"] / 1e6, s=3, alpha=0.25, color=COLORS[r],
                   label=f"{r}-rate regime")
    ax.set_title(f"{rt.capitalize()}-rate loans")
    ax.set_xlabel("Initial interest rate (%)")
    ax.set_yscale("log")
axes[0].set_ylabel("Loan amount ($M, log scale)")
axes[0].legend(markerscale=4)
fig.suptitle("Figure 1. Loan size vs. interest rate by regime (random sample of up to 15k loans per group)")
fig.tight_layout(); fig.savefig(OUT / "fig1_size_vs_rate.png", dpi=200); plt.close(fig)

# ---------- FIG 2: monthly volume vs avg rate ----------
m = (reg.assign(month=reg["approvaldate"].dt.to_period("M"))
     .groupby(["regime", "rate_type", "month"])
     .agg(loans=("loan_amt", "size"), avg_rate=("rate", "mean")).reset_index())
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, rt in zip(axes, ["fixed", "variable"]):
    for r in ["low", "high"]:
        s = m[(m["rate_type"] == rt) & (m["regime"] == r)]
        ax.scatter(s["avg_rate"], s["loans"], s=18, alpha=0.7, color=COLORS[r], label=f"{r}-rate regime")
    ax.set_title(f"{rt.capitalize()}-rate loans")
    ax.set_xlabel("Average initial rate that month (%)")
axes[0].set_ylabel("Loans approved per month")
axes[0].legend()
fig.suptitle("Figure 2. Monthly loan volume vs. average interest rate by regime (each dot = one month)")
fig.tight_layout(); fig.savefig(OUT / "fig2_volume_vs_rate.png", dpi=200); plt.close(fig)

# ---------- FIG 3: default rate by approval year ----------
full = df[df["approvaldate"] <= HIGH_END]      # only vintages with a full 36-month window
y = full.groupby(["approval_year", "rate_type"])["default_3yr"].mean().unstack() * 100
fig, ax = plt.subplots(figsize=(10, 5))
for rt, c in [("fixed", "#444444"), ("variable", "#e08e0b")]:
    if rt in y:
        ax.plot(y.index, y[rt], marker="o", color=c, label=f"{rt}-rate")
ax.axvspan(2022, 2023.5, color=COLORS["high"], alpha=0.12, label="high-rate regime")
for i, (a, b) in enumerate([(2009, 2015), (2020, 2021)]):
    ax.axvspan(a - 0.5, b + 0.5, color=COLORS["low"], alpha=0.08, label="low-rate regime" if i == 0 else None)
ax.set_xlabel("Approval year"); ax.set_ylabel("Default within 3 years (%)")
ax.set_title("Figure 3. 3-year default rate by approval year (blue = low-rate regime years)")
ax.legend(); fig.tight_layout(); fig.savefig(OUT / "fig3_default_by_year.png", dpi=200); plt.close(fig)

# ---------- FIG 4: SLOOS (credit tightness proxy) ----------
# FRED series DRTSCIS: net % of domestic banks tightening C&I loan standards for small firms
try:
    sl = pd.read_csv("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DRTSCIS",
                     parse_dates=[0], na_values=".")
    sl.columns = ["date", "net_tightening"]
    sl = sl[sl["date"] >= "2004-01-01"]
    sl.to_csv(OUT / "sloos_small_firms.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(sl["date"], sl["net_tightening"], color="#333333")
    ax.axhline(0, color="grey", lw=0.8)
    ax.axvspan(pd.Timestamp(HIGH_START), pd.Timestamp(HIGH_END), color=COLORS["high"], alpha=0.15, label="high-rate regime")
    for i, (a, b) in enumerate([("2009-01-01", "2015-12-31"), ("2020-01-01", "2021-12-31")]):
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=COLORS["low"], alpha=0.1, label="low-rate regime" if i == 0 else None)
    ax.set_ylabel("Net % of banks tightening")
    ax.set_title("Figure 4. SLOOS: C&I lending standards for small firms (blue = low-rate regime)")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / "fig4_sloos.png", dpi=200); plt.close(fig)
    hi_sl = sl[(sl["date"] >= HIGH_START) & (sl["date"] <= HIGH_END)]["net_tightening"].mean()
    lo_mask = ((sl["date"] >= "2009-01-01") & (sl["date"] <= "2015-12-31")) | \
              ((sl["date"] >= "2020-01-01") & (sl["date"] <= "2021-12-31"))
    lo_sl = sl[lo_mask]["net_tightening"].mean()
    print(f"\nSLOOS avg net tightening: high-rate regime {hi_sl:.1f}% | low-rate regime {lo_sl:.1f}%")
except Exception as e:
    print(f"\n(SLOOS download failed: {e}. Download DRTSCIS from fred.stlouisfed.org manually.)")

print(f"\nDone. Tables + figures saved in {OUT.resolve()}")
