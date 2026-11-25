# 09_rq3.py  Chunk S1: Probit AMEs per regime (frozen Option B models, no refit)
import pickle
import numpy as np
import pandas as pd

with open("optionB_results.pkl", "rb") as f:
    ob = pickle.load(f)
sets, pm = ob["sets"], ob["probit_models"]

rows = []
for name, m in pm.items():
    Xtr = sets[name][0]
    fr = m.get_margeff(at="overall", dummy=True).summary_frame()          # AMEs, index = feature
    fr = fr.rename(columns={"dy/dx": "ame", "Pr(>|z|)": "p"})[["ame", "p"]]
    binary = {c: set(np.unique(Xtr[c])) <= {0, 1} for c in fr.index}
    sd = {c: 1.0 if binary[c] else float(Xtr[c].std()) for c in fr.index}
    fr["ame_pp"] = 100 * fr["ame"]
    fr["std_pp"] = fr["ame_pp"] * pd.Series(sd)                # 1-SD effect (dummies: 0->1)
    fr["regime"] = name
    rows.append(fr.drop(columns="ame"))
ame = pd.concat(rows).rename_axis("feature").reset_index()

wide = ame.pivot(index="feature", columns="regime", values=["ame_pp", "std_pp", "p"])
wide.columns = [f"{a}_{b}" for a, b in wide.columns]
for r in ["high", "low"]:
    wide[f"rank_raw_{r}"] = wide[f"ame_pp_{r}"].abs().rank(ascending=False)
    wide[f"rank_std_{r}"] = wide[f"std_pp_{r}"].abs().rank(ascending=False)

wide = wide.sort_values("rank_std_high")
wide.to_csv("output/ame_by_regime.csv")
pd.set_option("display.width", 200, "display.max_columns", 20)
print(wide[["ame_pp_high", "p_high", "rank_std_high",
            "ame_pp_low", "p_low", "rank_std_low"]].head(15).round(3))
print("only in one regime:", wide.index[wide.isna().any(axis=1)].tolist())

# Chunk S2: refit tuned RF/XGB from frozen settings; verify against frozen predictions
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

with open("optionB_tuned_results.pkl", "rb") as f:
    tr = pickle.load(f)

models = {}
for name, (Xtr, ytr, Xte, yte) in sets.items():
    spw = (ytr == 0).sum() / (ytr == 1).sum()
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=tr["rf_leaf"][name],
                                max_features="sqrt", class_weight="balanced",
                                n_jobs=-1, random_state=42).fit(Xtr, ytr)
    xgb = XGBClassifier(**tr["xgb_par"][name], subsample=0.8, colsample_bytree=0.8,
                        scale_pos_weight=spw, eval_metric="auc",
                        n_jobs=-1, random_state=42).fit(Xtr, ytr)
    models[name] = {"rf": rf, "xgb": xgb}

    frozen = tr["results"][name]
    for k, m in [("rf", rf), ("xgb", xgb)]:
        p = m.predict_proba(Xte)[:, 1]
        print(f"{name} {k.upper()}: AUC {roc_auc_score(yte, p):.4f} vs frozen "
              f"{roc_auc_score(yte, frozen[k]):.4f} | max pred diff "
              f"{np.abs(p - frozen[k]).max():.1e}")

with open("rq3_models.pkl", "wb") as f:
    pickle.dump(models, f)
print("saved rq3_models.pkl")

# Chunk S3: SHAP on a fixed test subsample, grouped back into original data fields
import time
import shap
from sklearn.model_selection import train_test_split

with open("rq3_models.pkl", "rb") as f:
    models = pickle.load(f)

def group_of(c):
    for g in ["industry", "division", "processing", "business_age"]:
        if c.startswith(g + "_"):
            return g
    return c

N = 5000
imp, raw = {}, {}
for name, (Xtr, ytr, Xte, yte) in sets.items():
    Xs, _, ys, _ = train_test_split(Xte, yte, train_size=N, stratify=yte, random_state=42)
    m = pm[name]
    keep = [c for c in m.params.index if c != "const"]
    sv = {"probit": (Xs[keep].astype(float) - Xtr[keep].astype(float).mean()) * m.params[keep]}
    for k in ["rf", "xgb"]:
        t = time.time()
        v = shap.TreeExplainer(models[name][k]).shap_values(Xs)
        v = v[..., 1] if np.ndim(v) == 3 else v
        sv[k] = pd.DataFrame(v, index=Xs.index, columns=Xs.columns)
        print(f"{name} {k.upper()} SHAP: {time.time() - t:.0f}s")
    for k, df in sv.items():
        g = df.T.groupby(group_of).sum().T        # per loan: sum dummies within each field
        mabs = g.abs().mean()
        imp[(name, k)] = mabs / mabs.sum()        # share of the model's total importance
    raw[name] = {"X": Xs, "y": ys, "sv": sv}
    print(f"{name}: {len(ys)} loans, {int(ys.sum())} defaults in SHAP sample")

tab = pd.DataFrame(imp).fillna(0)
tab.columns = [f"{k}_{r}" for r, k in tab.columns]
out = pd.concat([(100 * tab).round(1), tab.rank(ascending=False).add_prefix("rank_")], axis=1)
out = out.sort_values("xgb_high", ascending=False)
out.to_csv("output/shap_grouped.csv")
with open("rq3_shap.pkl", "wb") as f:
    pickle.dump({"raw": raw, "imp": imp}, f)
print(out.iloc[:, :6])