# 11_rq3_seeds.py  Chunk S5: are the high-vs-low shifts stable across SHAP subsamples?
import pickle
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

with open("optionB_results.pkl", "rb") as f:
    ob = pickle.load(f)
sets, pm = ob["sets"], ob["probit_models"]
with open("rq3_models.pkl", "rb") as f:
    models = pickle.load(f)

def group_of(c):
    if c == "guar_share" or c.startswith("processing_"):
        return "program_terms"
    for g in ["industry", "division", "business_age"]:
        if c.startswith(g + "_"):
            return g
    return c

rows = []
for seed in [42, 1, 2, 3]:
    for name, (Xtr, ytr, Xte, yte) in sets.items():
        Xs, _, _, _ = train_test_split(Xte, yte, train_size=5000, stratify=yte, random_state=seed)
        keep = [c for c in pm[name].params.index if c != "const"]
        sv = {"probit": (Xs[keep].astype(float) - Xtr[keep].astype(float).mean())
                        * pm[name].params[keep]}
        for k in ["rf", "xgb"]:
            v = shap.TreeExplainer(models[name][k]).shap_values(Xs)
            v = v[..., 1] if np.ndim(v) == 3 else v
            sv[k] = pd.DataFrame(v, index=Xs.index, columns=Xs.columns)
        for k, df in sv.items():
            mabs = df.T.groupby(group_of).sum().T.abs().mean()
            for feat, val in (100 * mabs / mabs.sum()).items():
                rows.append((seed, name, k, feat, val))
    print(f"seed {seed} done")

df = pd.DataFrame(rows, columns=["seed", "regime", "model", "feature", "share"])
df.to_csv("output/shap_seeds.csv", index=False)
w = df.pivot_table(index=["feature", "model", "seed"], columns="regime", values="share")
w["diff"] = w["high"] - w["low"]
s = w.groupby(["feature", "model"])["diff"].agg(["mean", "min", "max"]).round(1)
pd.set_option("display.width", 220, "display.max_columns", 20)
print(s.unstack("model"))