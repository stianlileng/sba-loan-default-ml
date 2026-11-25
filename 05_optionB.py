import pickle
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score


def fix_high(X):
    """Merge zero-default categories in the high regime (separation fix)."""
    X = X.copy()
    X["processing_other"] = X["processing_other"] + X["processing_Working Capital CAPLine"]
    return X.drop(columns=["processing_Working Capital CAPLine",
                           "business_age_unanswered"])


# ---------- Load the midterm split ----------
with open("model_data.pkl", "rb") as f:
    d = pickle.load(f)

X_train, y_train = d["X_train"], d["y_train"]
X_test,  y_test  = d["X_test"],  d["y_test"]
reg_tr, reg_te   = d["regime_train"], d["regime_test"]

# ---------- Option B training sets ----------
hi = (reg_tr["regime"] == "high").values
lo = (reg_tr["regime"] == "low").values
n_high = hi.sum()

# High: all high-rate train loans (zero-default categories merged)
Xtr_hi = fix_high(X_train[hi].drop(columns="high_rate"))
ytr_hi = y_train[hi]

# Low: random draw of n_high loans, stratified on default
Xlo_all = X_train[lo].drop(columns="high_rate")
ylo_all = y_train[lo]
Xtr_lo, _, ytr_lo, _ = train_test_split(
    Xlo_all, ylo_all, train_size=n_high, stratify=ylo_all, random_state=42)

for name, Xs, ys in [("high", Xtr_hi, ytr_hi), ("low", Xtr_lo, ytr_lo)]:
    const = [c for c in Xs.columns if Xs[c].nunique() == 1]
    print(f"{name}: {Xs.shape}, defaults {int(ys.sum())} ({100*ys.mean():.2f}%)")
    print(f"  constant columns: {const}")

# ---------- Full test sets by regime (not size-matched) ----------
te_hi = (reg_te["regime"] == "high").values
te_lo = (reg_te["regime"] == "low").values
sets = {
    "high": (Xtr_hi, ytr_hi,
             fix_high(X_test[te_hi].drop(columns="high_rate")), y_test[te_hi]),
    "low":  (Xtr_lo, ytr_lo,
             X_test[te_lo].drop(columns="high_rate"), y_test[te_lo]),
}

# ---------- Probit per regime ----------
probit = {}
for name, (Xtr, ytr, Xte, yte) in sets.items():
    keep = [c for c in Xtr.columns if Xtr[c].nunique() > 1]
    m = sm.Probit(ytr, sm.add_constant(Xtr[keep].astype(float))).fit(disp=0, maxiter=200)
    p = m.predict(sm.add_constant(Xte[keep].astype(float), has_constant="add"))
    probit[name] = {"model": m, "keep": keep, "p": p}
    print(f"{name}: converged={m.mle_retvals['converged']}, "
          f"AUC={roc_auc_score(yte, p):.3f}, "
          f"pred {100*p.mean():.2f}% vs actual {100*yte.mean():.2f}%")

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

results = {}
for name, (Xtr, ytr, Xte, yte) in sets.items():
    spw = (ytr == 0).sum() / (ytr == 1).sum()

    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=50,
                                max_features="sqrt", class_weight="balanced",
                                n_jobs=-1, random_state=42).fit(Xtr, ytr)
    xgb = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8,
                        scale_pos_weight=spw, eval_metric="auc",
                        n_jobs=-1, random_state=42).fit(Xtr, ytr)

    results[name] = {"y": yte,
                     "probit": probit[name]["p"].values,
                     "rf": rf.predict_proba(Xte)[:, 1],
                     "xgb": xgb.predict_proba(Xte)[:, 1]}

    aucs = {k: roc_auc_score(yte, results[name][k]) for k in ["probit", "rf", "xgb"]}
    print(f"{name} (spw {spw:.0f}): Probit {aucs['probit']:.3f} | RF {aucs['rf']:.3f} | "
          f"XGB {aucs['xgb']:.3f} | RF-P {aucs['rf']-aucs['probit']:+.3f} | "
          f"XGB-P {aucs['xgb']-aucs['probit']:+.3f}")

rng = np.random.default_rng(42)
B = 1000
boot = {name: {"rf": [], "xgb": []} for name in results}

for b in range(B):
    for name, r in results.items():
        y_all = r["y"].values
        idx = rng.integers(0, len(y_all), len(y_all))
        y = y_all[idx]
        ap = roc_auc_score(y, r["probit"][idx])
        for k in ["rf", "xgb"]:
            boot[name][k].append(roc_auc_score(y, r[k][idx]) - ap)

def edge(name, k):
    r = results[name]
    return roc_auc_score(r["y"], r[k]) - roc_auc_score(r["y"], r["probit"])

for k in ["rf", "xgb"]:
    h, l = np.array(boot["high"][k]), np.array(boot["low"][k])
    rows = [("high", edge("high", k), h),
            ("low",  edge("low", k),  l),
            ("high-low", edge("high", k) - edge("low", k), h - l)]
    for label, pt, arr in rows:
        lo_ci, hi_ci = np.percentile(arr, [2.5, 97.5])
        print(f"{k.upper():3s} - Probit  {label:8s} {pt:+.3f} [{lo_ci:+.3f}, {hi_ci:+.3f}]")

with open("optionB_results.pkl", "wb") as f:
    pickle.dump({"results": results, "boot": boot, "sets": sets,
                 "probit_models": {k: v["model"] for k, v in probit.items()}}, f)
print("saved optionB_results.pkl")