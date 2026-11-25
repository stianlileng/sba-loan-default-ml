# 07_tuned.py  Chunk T3a: refit tuned RF/XGB on full regime train, score test once
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

with open("optionB_results.pkl", "rb") as f:
    ob = pickle.load(f)
sets, old = ob["sets"], ob["results"]

import json
with open("output/tuned_params.json") as f:       # written by 06_tune.py (the 1-SE picks)
    _tp = json.load(f)
RF_LEAF = _tp["rf_leaf"]
XGB_PAR = {k: dict(max_depth=v["depth"], learning_rate=v["lr"], n_estimators=v["trees"]) for k, v in _tp["xgb"].items()}
print("tuned params from 06:", RF_LEAF, XGB_PAR)

tuned = {}
for name, (Xtr, ytr, Xte, yte) in sets.items():
    spw = (ytr == 0).sum() / (ytr == 1).sum()
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=RF_LEAF[name],
                                max_features="sqrt", class_weight="balanced",
                                n_jobs=-1, random_state=42).fit(Xtr, ytr)
    xgb = XGBClassifier(**XGB_PAR[name], subsample=0.8, colsample_bytree=0.8,
                        scale_pos_weight=spw, eval_metric="auc",
                        n_jobs=-1, random_state=42).fit(Xtr, ytr)
    tuned[name] = {"y": yte, "probit": old[name]["probit"],
                   "rf": rf.predict_proba(Xte)[:, 1],
                   "xgb": xgb.predict_proba(Xte)[:, 1]}
    a = {k: roc_auc_score(yte, tuned[name][k]) for k in ["probit", "rf", "xgb"]}
    print(f"{name}: Probit {a['probit']:.3f} | RF {a['rf']:.3f} | XGB {a['xgb']:.3f} "
          f"| RF-P {a['rf']-a['probit']:+.3f} | XGB-P {a['xgb']-a['probit']:+.3f}")

with open("optionB_tuned_preds.pkl", "wb") as f:
    pickle.dump({"results": tuned, "rf_leaf": RF_LEAF, "xgb_par": XGB_PAR}, f)

# Chunk T3b: 1,000 paired bootstrap draws on tuned predictions
import numpy as np

rng = np.random.default_rng(42)
B = 1000
boot = {name: {"rf": [], "xgb": []} for name in tuned}

for b in range(B):
    for name, r in tuned.items():
        y_all = r["y"].values
        idx = rng.integers(0, len(y_all), len(y_all))
        y = y_all[idx]
        ap = roc_auc_score(y, r["probit"][idx])
        for k in ["rf", "xgb"]:
            boot[name][k].append(roc_auc_score(y, r[k][idx]) - ap)

def edge(name, k):
    r = tuned[name]
    return roc_auc_score(r["y"], r[k]) - roc_auc_score(r["y"], r["probit"])

for k in ["rf", "xgb"]:
    h, l = np.array(boot["high"][k]), np.array(boot["low"][k])
    for label, pt, arr in [("high", edge("high", k), h),
                           ("low",  edge("low", k),  l),
                           ("high-low", edge("high", k) - edge("low", k), h - l)]:
        lo_ci, hi_ci = np.percentile(arr, [2.5, 97.5])
        print(f"{k.upper():3s} - Probit  {label:8s} {pt:+.3f} [{lo_ci:+.3f}, {hi_ci:+.3f}]")

with open("optionB_tuned_results.pkl", "wb") as f:
    pickle.dump({"results": tuned, "boot": boot,
                 "rf_leaf": RF_LEAF, "xgb_par": XGB_PAR}, f)
print("saved optionB_tuned_results.pkl")