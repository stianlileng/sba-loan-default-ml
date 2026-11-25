# 16_oot.py  Chunk O1: out-of-time check, low-trained frozen models scored on high test
import pickle
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

with open("model_data.pkl", "rb") as f:
    d = pickle.load(f)
with open("optionB_results.pkl", "rb") as f:
    pm = pickle.load(f)["probit_models"]
with open("rq3_models.pkl", "rb") as f:
    models = pickle.load(f)

te_hi = (d["regime_test"]["regime"] == "high").values
Xte = d["X_test"][te_hi].drop(columns="high_rate")     # unmerged columns = low model's columns
yte = d["y_test"][te_hi]

keep = [c for c in pm["low"].params.index if c != "const"]
oot = {"probit": pm["low"].predict(sm.add_constant(Xte[keep].astype(float), has_constant="add")).values,
       "rf":  models["low"]["rf"].predict_proba(Xte)[:, 1],
       "xgb": models["low"]["xgb"].predict_proba(Xte)[:, 1]}

with open("optionB_tuned_results.pkl", "rb") as f:
    _hi = pickle.load(f)["results"]["high"]
inreg = {k: roc_auc_score(_hi["y"], _hi[k]) for k in ["probit", "rf", "xgb"]}   # computed, not hard-coded
print(f"high test: {len(yte):,} loans, {int(yte.sum())} defaults")
for k, p in oot.items():
    a = roc_auc_score(yte, p)
    print(f"{k:6s} OOT AUC {a:.3f} | in-regime {inreg[k]:.3f} | drop {a - inreg[k]:+.3f} "
          f"| pred {100*p.mean():.2f}% vs actual {100*yte.mean():.2f}%")

# Chunk O2: paired bootstrap (B = 1,000, seed 42) on the high test set
import numpy as np

with open("optionB_tuned_results.pkl", "rb") as f:
    inr = pickle.load(f)["results"]["high"]          # frozen in-regime high preds
assert (inr["y"].index == yte.index).all(), "test rows don't line up"

y_all = yte.values
P = {"oot": oot, "in": {k: np.asarray(inr[k]) for k in ["probit", "rf", "xgb"]}}

def edges(idx):
    y = y_all[idx]
    out = {}
    for s in ["oot", "in"]:
        ap = roc_auc_score(y, P[s]["probit"][idx])
        for k in ["rf", "xgb"]:
            out[(s, k)] = roc_auc_score(y, P[s][k][idx]) - ap
    return out

pt = edges(np.arange(len(y_all)))
rng = np.random.default_rng(42)
draws = [edges(rng.integers(0, len(y_all), len(y_all))) for _ in range(1000)]

for k in ["rf", "xgb"]:
    o = np.array([dd[("oot", k)] for dd in draws])
    i = np.array([dd[("in", k)] for dd in draws])
    for lab, val, arr in [("OOT edge", pt[("oot", k)], o),
                          ("in-regime edge", pt[("in", k)], i),
                          ("in - OOT", pt[("in", k)] - pt[("oot", k)], i - o)]:
        lo_ci, hi_ci = np.percentile(arr, [2.5, 97.5])
        print(f"{k.upper():3s}-P {lab:15s} {val:+.3f} [{lo_ci:+.3f}, {hi_ci:+.3f}]")

# Chunk O3: CI on the AUC drop (OOT - in-regime) per model, then save
rng = np.random.default_rng(42)
dr = {k: [] for k in ["probit", "rf", "xgb"]}
for _ in range(1000):
    idx = rng.integers(0, len(y_all), len(y_all))
    y = y_all[idx]
    for k in dr:
        dr[k].append(roc_auc_score(y, P["oot"][k][idx]) - roc_auc_score(y, P["in"][k][idx]))
for k, arr in dr.items():
    val = roc_auc_score(y_all, P["oot"][k]) - roc_auc_score(y_all, P["in"][k])
    lo_ci, hi_ci = np.percentile(arr, [2.5, 97.5])
    print(f"{k:6s} drop {val:+.3f} [{lo_ci:+.3f}, {hi_ci:+.3f}]")

with open("oot_results.pkl", "wb") as f:
    pickle.dump({"oot_preds": oot, "edge_draws": draws, "drop_draws": dr, "B": 1000, "seed": 42}, f)
print("saved oot_results.pkl")