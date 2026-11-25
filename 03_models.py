import pandas as pd
import numpy as np

df = pd.read_csv("sba7a_clean.csv", low_memory=False)
df = df[df["regime"].isin(["low", "high"])].copy()

# Robustness version
df["regime_robust"] = df["regime"]
df.loc[df["approval_year"].isin([2009, 2020, 2021]), "regime_robust"] = "other"

print("Main:\n", df["regime"].value_counts())
print("\nRobustness:\n", df["regime_robust"].value_counts())

# ---------- CHUNK 2a: NUMERIC + YES/NO FEATURES ----------
def num(col):
    """Text column -> number (strips $ and commas; junk becomes blank)."""
    return pd.to_numeric(df[col].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")

# Numeric features
df["log_loan_amt"] = np.log(num("grossapproval"))
df["guar_share"]   = num("sbaguaranteedapproval") / num("grossapproval")
df["rate"]         = num("initialinterestrate")
df["term"]         = num("terminmonths")
df["jobs"]         = num("jobssupported")

# Yes/no features -> 1/0
def yes(col, value="Y"):
    return (df[col].astype(str).str.strip().str.upper() == value).astype(int)

df["variable_rate"] = (df["rate_type"] == "variable").astype(int)
df["corporation"]   = yes("businesstype", "CORPORATION")
df["collateral"]    = yes("collateralind")
df["revolver"]      = yes("revolverstatus")
df["franchise"]     = df["franchisecode"].notna().astype(int)

NUMERIC = ["log_loan_amt", "guar_share", "rate", "term", "jobs"]
BINARY  = ["variable_rate", "corporation", "collateral", "revolver", "franchise"]

# Drop loans missing any numeric feature (e.g. no interest rate)
df = df.replace([np.inf, -np.inf], np.nan)
before = len(df)
df = df.dropna(subset=NUMERIC)
print(f"Dropped {before - len(df):,} loans with missing numeric features -> {len(df):,} left")

# Drop impossible values (data errors)
bad = (df["rate"] < 3.25) | (df["term"] <= 0)
print(f"Dropped {bad.sum():,} loans with impossible rate/term")
df = df[~bad].copy()

# Winsorize extreme-but-possible values at the 99th percentile
for col in ["jobs", "term"]:
    cap = df[col].quantile(0.99)
    print(f"Capping {col} at {cap:.0f} (affects {(df[col] > cap).sum():,} loans)")
    df[col] = df[col].clip(upper=cap)

print(df[NUMERIC + BINARY].describe().T[["mean", "min", "max"]].round(2))
NUMERIC = [c for c in NUMERIC if c != "term"]   # term leaks (updated after default)

# ---------- CHUNK 2b: CATEGORY FEATURES ----------
# Business age: text -> 4 clean groups (unanswered is its own group, not dropped)
# Business age: map every exact SBA label to one of 4 groups
# (SBA used two labeling systems: 2009-15 detailed, 2020+ simple)
AGE_MAP = {
    "Startup, Loan Funds will Open Business": "startup",
    "New, Less than 1 Year old":              "young",        # old system
    "New Business or 2 years or less":        "young",        # new system
    "Existing, 5 or more years":              "established",  # old
    "Less than 5 years old but at least 4":   "established",  # old
    "Less than 4 years old but at least 3":   "established",  # old
    "Less than 3 years old but at least 2":   "established",  # old
    "Existing or more than 2 years old":      "established",  # new
    "Change of Ownership":                    "established",  # new (existing business, new owner)
}
df["business_age"] = df["businessage"].str.strip().map(AGE_MAP).fillna("unanswered")

# Industry = first 2 digits of NAICS (44 = retail, 72 = restaurants/hotels ...)
df["industry"] = df["naicscode"].astype(str).str[:2]

# Census divisions (9 regions); territories like PR/GU -> "other"
DIVISIONS = {
    "New England":        "CT ME MA NH RI VT",
    "Middle Atlantic":    "NJ NY PA",
    "East North Central": "IL IN MI OH WI",
    "West North Central": "IA KS MN MO NE ND SD",
    "South Atlantic":     "DE DC FL GA MD NC SC VA WV",
    "East South Central": "AL KY MS TN",
    "West South Central": "AR LA OK TX",
    "Mountain":           "AZ CO ID MT NV NM UT WY",
    "Pacific":            "AK CA HI OR WA",
}
STATE_TO_DIV = {st: div for div, states in DIVISIONS.items() for st in states.split()}
df["division"] = df["projectstate"].map(STATE_TO_DIV).fillna("other")

df["processing"] = df["processingmethod"].astype(str).str.strip()

# Lump tiny groups (<0.5% of loans) into "other" so the Probit doesn't break
def lump_rare(col, min_share=0.005):
    shares = df[col].value_counts(normalize=True)
    rare = shares[shares < min_share].index
    df.loc[df[col].isin(rare), col] = "other"

for col in ["industry", "processing"]:
    lump_rare(col)

CATEGORY = ["business_age", "industry", "division", "processing"]
for col in CATEGORY:
    print(f"\n{col}:\n", df[col].value_counts().head(12).to_string())

    # ---------- CHUNK 2c: DUMMIES -> MODEL-READY X and y ----------
# Check: which processing programs exist in which regime?
print("\nProcessing method by regime:\n", pd.crosstab(df["processing"], df["regime"]))

# Turn each category into 0/1 dummy columns
X = pd.get_dummies(df[NUMERIC + BINARY + CATEGORY], columns=CATEGORY,
                   drop_first=True, dtype=int)
y = df["default_3yr"]

print(f"\nX: {X.shape[0]:,} loans x {X.shape[1]} features | default rate {y.mean():.2%}")
print(list(X.columns))

from sklearn.model_selection import train_test_split

# ---------- CHUNK 3: TRAIN / TEST SPLIT ----------
# Pooled design (Option A): one model for all loans, with a HighRate dummy
X["high_rate"] = (df["regime"] == "high").astype(int)

# 70% train / 30% test, keeping the same mix of regime x default in both
strata = df["regime"] + "_" + df["default_3yr"].astype(str)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=strata)

# Check: loans, defaults, and default rate in each piece
check = pd.DataFrame({
    "set":     ["train"] * len(X_train) + ["test"] * len(X_test),
    "regime":  df.loc[list(X_train.index) + list(X_test.index), "regime"].values,
    "default": pd.concat([y_train, y_test]).values})
print(check.groupby(["set", "regime"])["default"]
      .agg(loans="size", defaults="sum", rate="mean").round(4))

import statsmodels.api as sm
from ame_utils import ame_frame   # memory-light AMEs (statsmodels get_margeff needs >7 GB here)

# ---------- CHUNK 4a: POOLED PROBIT (main effects) ----------
# Add an intercept column (statsmodels doesn't add one automatically)
Xp_train = sm.add_constant(X_train.astype(float))
Xp_test  = sm.add_constant(X_test.astype(float), has_constant="add")

# Fit on training loans only
probit = sm.Probit(y_train, Xp_train).fit(maxiter=100, disp=False)
print("Converged:", probit.mle_retvals["converged"])
print(f"Pseudo R2: {probit.prsquared:.4f} | Log-lik: {probit.llf:,.0f}")

# Key coefficients (the dummies can wait)
key = ["high_rate"] + NUMERIC + BINARY
print(probit.summary2().tables[1].loc[key, ["Coef.", "Std.Err.", "P>|z|"]].round(4))

# Sanity check: average predicted vs actual default rate, by regime (test set)
p_test = probit.predict(Xp_test)
reg_test = df.loc[X_test.index, "regime"]
print(pd.DataFrame({"actual": y_test, "predicted": p_test})
      .groupby(reg_test).mean().round(4))

# ---------- CHUNK 4b: AVERAGE MARGINAL EFFECTS ----------
# Average effect across all training loans; dummies = 0 -> 1 switch
me_tab = ame_frame(probit, Xp_train)
me_tab["pp"] = me_tab["dy/dx"] * 100          # percentage points
print(me_tab.loc[key, ["pp", "Pr(>|z|)"]].round(3))

# ---------- CHUNK 4c: HIGH_RATE INTERACTIONS ----------
INTERACT = ["variable_rate"]   # optional: add "business_age_startup"

def add_inter(Xp):
    Xp = Xp.copy()
    for v in INTERACT:
        Xp[f"high_x_{v}"] = Xp["high_rate"] * Xp[v]
    return Xp

probit_i = sm.Probit(y_train, add_inter(Xp_train)).fit(maxiter=100, disp=False)
print("Converged:", probit_i.mle_retvals["converged"])
print(f"Pseudo R2: {probit_i.prsquared:.4f} (main effects: {probit.prsquared:.4f})")
cols = ["high_rate"] + INTERACT + [f"high_x_{v}" for v in INTERACT]
print(probit_i.summary2().tables[1].loc[cols, ["Coef.", "Std.Err.", "P>|z|"]].round(4))

# Regime effect in pp, separately for fixed vs variable loans:
# predict every training loan as if high vs low regime, then compare
def predict_as(regime):
    Xc = Xp_train.copy()
    Xc["high_rate"] = regime
    return probit_i.predict(add_inter(Xc))

effect = (predict_as(1) - predict_as(0)) * 100
rate_type = X_train["variable_rate"].map({0: "fixed", 1: "variable"})
print("\nRegime effect (pp) by rate type:\n", effect.groupby(rate_type).mean().round(3))

# ---- Table 8: Probit AMEs (pp), discrete change for 0/1 dummies ----
ame = ame_frame(probit, Xp_train)
ame = ame.rename(columns={"dy/dx": "AME", "Std. Err.": "SE", "Pr(>|z|)": "p"})
ame["AME_pp"] = (ame["AME"] * 100).round(3)
ame["SE_pp"] = (ame["SE"] * 100).round(3)
ame["stars"] = ame["p"].apply(lambda p: "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else "")

rows = ["high_rate", "variable_rate", "rate", "log_loan_amt", "guar_share",
        "collateral", "revolver", "franchise", "jobs", "corporation"]
print(ame.loc[[r for r in rows if r in ame.index], ["AME_pp", "SE_pp", "p", "stars"]].round({"p": 4}))

# ---------- CHUNK 4d: SAVE EVERYTHING FOR 04_ml.py ----------
import pickle

with open("model_data.pkl", "wb") as f:
    pickle.dump({
        "X_train": X_train.astype("float32"),   # float32 = half the file size
        "X_test":  X_test.astype("float32"),
        "y_train": y_train, "y_test": y_test,
        "regime_train": df.loc[X_train.index, ["regime", "regime_robust"]],
        "regime_test":  df.loc[X_test.index,  ["regime", "regime_robust"]],
        "p_probit": p_test,                     # main-effects Probit test predictions
    }, f)
print("Saved model_data.pkl")
