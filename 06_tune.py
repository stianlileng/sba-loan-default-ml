# 06_tune.py  5-fold stratified CV per regime (train set only), 1-SE rule picks the simplest setting.
# RF: grid over min_samples_leaf (simplest = largest leaf). XGB: grid over depth x lr x trees (simplest = shallowest, fewest trees).
# Writes output/tune_rf.csv, output/tune_xgb.csv and output/tuned_params.json (read by 07_tuned.py).
import pickle, json
import numpy as np
import pandas as pd
from itertools import product
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

with open("optionB_results.pkl", "rb") as f:
    ob = pickle.load(f)
sets = ob["sets"]          # name -> (Xtr, ytr, Xte, yte)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def pick_1se(df, sort_cols, ascending):
    best = df.loc[df["cv_auc"].idxmax()]
    cutoff = best["cv_auc"] - best["sd"] / np.sqrt(5)
    ok = df[df["cv_auc"] >= cutoff]
    return ok.sort_values(sort_cols, ascending=ascending).iloc[0], cutoff

# ---- T1: Random Forest
LEAF_GRID = [10, 25, 50, 100, 200]
rf_cv = []
for name in ["high", "low"]:
    Xtr, ytr = sets[name][0], sets[name][1]
    for leaf in LEAF_GRID:
        rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=leaf, max_features="sqrt",
                                    class_weight="balanced", n_jobs=-1, random_state=42)
        s = cross_val_score(rf, Xtr, ytr, cv=cv, scoring="roc_auc")
        rf_cv.append({"regime": name, "min_leaf": leaf, "cv_auc": s.mean(), "sd": s.std()})
        print(f"{name} leaf {leaf:>3}: CV AUC {s.mean():.3f} (sd {s.std():.3f})", flush=True)
rf_cv = pd.DataFrame(rf_cv)
rf_cv.to_csv("output/tune_rf.csv", index=False)
rf_pick = {}
for name in ["high", "low"]:
    d = rf_cv[rf_cv["regime"] == name]
    pick, cut = pick_1se(d, ["min_leaf"], [False])
    rf_pick[name] = int(pick.min_leaf)
    print(f"RF {name}: 1-SE cutoff {cut:.4f} -> min_leaf {int(pick.min_leaf)} (CV {pick.cv_auc:.3f})", flush=True)

# ---- T2: XGBoost
DEPTH, LR, TREES = [2, 3, 4, 5], [0.03, 0.1], [200, 400, 800]
xgb_cv = []
for name in ["high", "low"]:
    Xtr, ytr = sets[name][0], sets[name][1]
    spw = (ytr == 0).sum() / (ytr == 1).sum()
    for depth, lr, n in product(DEPTH, LR, TREES):
        xgb = XGBClassifier(n_estimators=n, max_depth=depth, learning_rate=lr, subsample=0.8,
                            colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="auc",
                            n_jobs=-1, random_state=42)
        s = cross_val_score(xgb, Xtr, ytr, cv=cv, scoring="roc_auc")
        xgb_cv.append({"regime": name, "depth": depth, "lr": lr, "trees": n, "cv_auc": s.mean(), "sd": s.std()})
        print(f"XGB {name} d{depth} lr{lr} n{n}: {s.mean():.4f}", flush=True)
xgb_cv = pd.DataFrame(xgb_cv)
xgb_cv.to_csv("output/tune_xgb.csv", index=False)
xgb_pick = {}
for name in ["high", "low"]:
    d = xgb_cv[xgb_cv["regime"] == name]
    pick, cut = pick_1se(d, ["depth", "trees"], [True, True])
    xgb_pick[name] = {"depth": int(pick.depth), "lr": float(pick.lr), "trees": int(pick.trees)}
    print(f"XGB {name}: 1-SE cutoff {cut:.4f} -> {xgb_pick[name]} (CV {pick.cv_auc:.3f})", flush=True)

with open("output/tuned_params.json", "w") as f:
    json.dump({"rf_leaf": rf_pick, "xgb": xgb_pick}, f, indent=2)
print("saved output/tuned_params.json")
