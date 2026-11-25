# 15_loose_ends.py  Chunk L1: confirm model sample size from the frozen split
import pickle
with open("model_data.pkl", "rb") as f:
    d = pickle.load(f)
n = len(d["X_train"]) + len(d["X_test"])
print(f"model sample: {n:,} | dropped from 449,155 regime sample: {449_155 - n:,}")

# 15_loose_ends.py  Chunk L2: split the 3,203 into its two drop steps (read-only replay of 03 lines 1-47)
import numpy as np
import pandas as pd

df = pd.read_csv("sba7a_clean.csv", low_memory=False)
df = df[df["regime"].isin(["low", "high"])].copy()

def num(col):
    return pd.to_numeric(df[col].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")

f = pd.DataFrame({"log_loan_amt": np.log(num("grossapproval")),
                  "guar_share": num("sbaguaranteedapproval") / num("grossapproval"),
                  "rate": num("initialinterestrate"), "term": num("terminmonths"),
                  "jobs": num("jobssupported")}).replace([np.inf, -np.inf], np.nan)

miss = f.isna().any(axis=1)
print(f"regime sample: {len(f):,}")
print(f"step 1 missing numeric: {miss.sum():,}  | by column: {f.isna().sum()[f.isna().sum() > 0].to_dict()}")
g = f[~miss]
bad = (g["rate"] < 3.25) | (g["term"] <= 0)
print(f"step 2 impossible rate/term: {bad.sum():,}  "
      f"(rate<3.25: {(g['rate'] < 3.25).sum():,}, term<=0: {(g['term'] <= 0).sum():,}, both overlap counted once)")
print(f"left: {len(g) - bad.sum():,}")