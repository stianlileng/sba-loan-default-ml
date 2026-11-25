# 10_rq3_table.py  Chunk S4: grouped SHAP shares, guar_share + processing = program terms
import pickle
import pandas as pd

with open("rq3_shap.pkl", "rb") as f:
    raw = pickle.load(f)["raw"]

def group_of(c):
    if c == "guar_share" or c.startswith("processing_"):
        return "program_terms"
    for g in ["industry", "division", "business_age"]:
        if c.startswith(g + "_"):
            return g
    return c

imp = {}
for name in ["high", "low"]:
    for k, df in raw[name]["sv"].items():
        mabs = df.T.groupby(group_of).sum().T.abs().mean()
        imp[(name, k)] = 100 * mabs / mabs.sum()

tab = pd.DataFrame(imp).fillna(0)
tab.columns = [f"{k}_{r}" for r, k in tab.columns]
order = ["probit_high", "rf_high", "xgb_high", "probit_low", "rf_low", "xgb_low"]
rank = tab[order].rank(ascending=False, method="min").astype(int).add_prefix("rank_")
out = pd.concat([tab[order].round(1), rank], axis=1).sort_values("xgb_high", ascending=False)
out.to_csv("output/shap_grouped_final.csv")
pd.set_option("display.width", 220, "display.max_columns", 20)
print(out)