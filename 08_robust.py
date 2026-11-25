# 08_robust.py  Chunk R1: build retrained 2010-15 low sample
import pickle
import numpy as np
from sklearn.model_selection import train_test_split

with open("model_data.pkl", "rb") as f:
    d = pickle.load(f)
X_train, y_train = d["X_train"], d["y_train"]
X_test,  y_test  = d["X_test"],  d["y_test"]
reg_tr, reg_te   = d["regime_train"], d["regime_test"]
print(reg_tr["regime_robust"].value_counts(dropna=False))

n_high = int((reg_tr["regime"] == "high").sum())
rlo_tr = (reg_tr["regime_robust"] == "low").values
rlo_te = (reg_te["regime_robust"] == "low").values

Xlo_all = X_train[rlo_tr].drop(columns="high_rate")
ylo_all = y_train[rlo_tr]
Xtr_r, _, ytr_r, _ = train_test_split(
    Xlo_all, ylo_all, train_size=n_high, stratify=ylo_all, random_state=42)
Xte_r = X_test[rlo_te].drop(columns="high_rate")
yte_r = y_test[rlo_te]

print(f"robust low train: {Xtr_r.shape}, defaults {int(ytr_r.sum())} ({100*ytr_r.mean():.2f}%)")
print(f"robust low test: {len(yte_r)} loans, defaults {int(yte_r.sum())}")

const = [c for c in Xtr_r.columns if Xtr_r[c].nunique() == 1]
dummies = [c for c in Xtr_r.columns if set(np.unique(Xtr_r[c])) <= {0, 1}]
zero_def = [(c, int(Xtr_r[c].sum())) for c in dummies
            if Xtr_r[c].sum() > 0 and ytr_r[Xtr_r[c] == 1].sum() == 0]
print("constant:", const)
print("zero-default dummies (col, n loans):", zero_def)

# Chunk R2: fit Probit / tuned RF / tuned XGB on 2010-15 low; reuse high
import statsmodels.api as sm
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

with open("optionB_tuned_results.pkl", "rb") as f:
    tr = pickle.load(f)

keep = [c for c in Xtr_r.columns if Xtr_r[c].nunique() > 1]
m = sm.Probit(ytr_r, sm.add_constant(Xtr_r[keep].astype(float))).fit(disp=0, maxiter=200)
p_probit = m.predict(sm.add_constant(Xte_r[keep].astype(float), has_constant="add")).values
print(f"Probit converged={m.mle_retvals['converged']}, "
      f"pred {100*p_probit.mean():.2f}% vs actual {100*yte_r.mean():.2f}%")

spw = (ytr_r == 0).sum() / (ytr_r == 1).sum()
rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=tr["rf_leaf"]["low"],
                            max_features="sqrt", class_weight="balanced",
                            n_jobs=-1, random_state=42).fit(Xtr_r, ytr_r)
xgb = XGBClassifier(**tr["xgb_par"]["low"], subsample=0.8, colsample_bytree=0.8,
                    scale_pos_weight=spw, eval_metric="auc",
                    n_jobs=-1, random_state=42).fit(Xtr_r, ytr_r)

robust = {"high": tr["results"]["high"],
          "low": {"y": yte_r, "probit": p_probit,
                  "rf": rf.predict_proba(Xte_r)[:, 1],
                  "xgb": xgb.predict_proba(Xte_r)[:, 1]}}

for name, r in robust.items():
    a = {k: roc_auc_score(r["y"], r[k]) for k in ["probit", "rf", "xgb"]}
    print(f"{name} (spw {spw:.0f}): Probit {a['probit']:.3f} | RF {a['rf']:.3f} | "
          f"XGB {a['xgb']:.3f} | RF-P {a['rf']-a['probit']:+.3f} | "
          f"XGB-P {a['xgb']-a['probit']:+.3f}")

# Chunk R3: 1,000 paired bootstrap draws, robustness spec
rng = np.random.default_rng(42)
B = 1000
boot_r = {name: {"rf": [], "xgb": []} for name in robust}

for b in range(B):
    for name, r in robust.items():
        y_all = np.asarray(r["y"])
        idx = rng.integers(0, len(y_all), len(y_all))
        y = y_all[idx]
        ap = roc_auc_score(y, r["probit"][idx])
        for k in ["rf", "xgb"]:
            boot_r[name][k].append(roc_auc_score(y, r[k][idx]) - ap)

def edge_r(name, k):
    r = robust[name]
    return roc_auc_score(r["y"], r[k]) - roc_auc_score(r["y"], r["probit"])

for k in ["rf", "xgb"]:
    h, l = np.array(boot_r["high"][k]), np.array(boot_r["low"][k])
    d_hl = h - l
    for label, pt, arr in [("high", edge_r("high", k), h),
                           ("low",  edge_r("low", k),  l),
                           ("high-low", edge_r("high", k) - edge_r("low", k), d_hl)]:
        lo_ci, hi_ci = np.percentile(arr, [2.5, 97.5])
        print(f"{k.upper():3s} - Probit  {label:8s} {pt:+.4f} [{lo_ci:+.4f}, {hi_ci:+.4f}]")
    print(f"    share of high-low draws <= 0: {(d_hl <= 0).mean():.3f}")

with open("robust_tuned_results.pkl", "wb") as f:
    pickle.dump({"results": robust, "boot": boot_r}, f)
print("saved robust_tuned_results.pkl")