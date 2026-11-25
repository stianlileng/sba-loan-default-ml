# 14_figs.py  Figures from frozen outputs (no models refit)
import pickle
import pandas as pd
import matplotlib.pyplot as plt

# ---------- Chunk G1: Figure 5, grouped SHAP shares low vs high (frozen 10 output) ----------
t = pd.read_csv("output/shap_grouped_final.csv", index_col=0)
LAB = {"log_loan_amt": "Loan size", "rate": "Interest rate", "program_terms": "Program terms",
       "division": "Region", "industry": "Industry", "business_age": "Business age",
       "collateral": "Collateral", "revolver": "Revolving line", "variable_rate": "Variable rate",
       "jobs": "Jobs", "franchise": "Franchise", "corporation": "Corporation"}
order = t["xgb_low"].sort_values().index          # same row order in every panel

fig, axes = plt.subplots(1, 3, figsize=(12, 5), sharey=True)
for ax, (m, title) in zip(axes, [("probit", "Probit"), ("rf", "Random Forest"), ("xgb", "XGBoost")]):
    lo, hi = t.loc[order, f"{m}_low"], t.loc[order, f"{m}_high"]
    y = range(len(order))
    ax.hlines(y, lo, hi, color="grey", lw=1.5)
    ax.scatter(hi, y, color="tab:red", s=45, label="High rates", zorder=3)
    ax.scatter(lo, y, facecolors="none", edgecolors="tab:blue", s=90, lw=1.5,
               label="Low rates", zorder=4)   # hollow ring on top, so equal values show both
    ax.set_title(title)
    ax.set_xlabel("Share of mean |SHAP| (%)")
    ax.grid(axis="x", alpha=0.3)
axes[0].set_yticks(range(len(order)))
axes[0].set_yticklabels([LAB.get(f, f) for f in order])
axes[0].legend(loc="lower right", frameon=False)
fig.tight_layout()
fig.savefig("output/fig5_shap_shares.png", dpi=300)
print("saved output/fig5_shap_shares.png")
print(t.loc[order[::-1], ["probit_low", "probit_high", "rf_low", "rf_high", "xgb_low", "xgb_high"]])

# ---------- Chunk G1b: do the shifts survive putting revolver in program terms? ----------
with open("rq3_shap.pkl", "rb") as f:
    raw = pickle.load(f)["raw"]

def group_alt(c):
    if c in ("guar_share", "revolver") or c.startswith("processing_"):
        return "program_terms"
    for g in ["industry", "division", "business_age"]:
        if c.startswith(g + "_"):
            return g
    return c

sh = {}
for name in ["high", "low"]:
    for k, df in raw[name]["sv"].items():
        mabs = df.T.groupby(group_alt).sum().T.abs().mean()
        sh[(k, name)] = 100 * mabs / mabs.sum()

s = pd.DataFrame(sh)
feats = ["rate", "division", "business_age", "program_terms"]
diff = pd.DataFrame({k: s[(k, "high")] - s[(k, "low")] for k in ["probit", "rf", "xgb"]})
print("\nhigh minus low share (pts), revolver grouped with program terms:")
print(diff.loc[feats].round(1))