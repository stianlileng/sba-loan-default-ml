# 12_dollars.py  Chunk D1: can we attach charge-off dollars to the test loans?
import pickle
import numpy as np
import pandas as pd

with open("optionB_results.pkl", "rb") as f:
    sets = pickle.load(f)["sets"]

df = pd.read_csv("sba7a_clean.csv", low_memory=False)
cols = {c.lower(): c for c in df.columns}
print(df.shape)
print("money columns:", [c for c in df.columns
                         if any(w in c.lower() for w in ["gross", "chargeoff", "approval"])])

ga, co = cols.get("grossapproval"), cols.get("grosschargeoffamount")
for name, (Xtr, ytr, Xte, yte) in sets.items():
    inside = Xte.index.isin(df.index).mean()
    print(f"\n{name}: {len(Xte)} test loans, share of index found in CSV {inside:.3f}")
    if inside == 1 and ga:
        m = df.loc[Xte.index]
        diff = np.abs(m[ga] - np.exp(Xte["log_loan_amt"].astype(float)))
        print(f"  loan amount match: median |diff| ${diff.median():,.2f}, max ${diff.max():,.0f}")
        if co:
            c = m[co].fillna(0)
            print(f"  defaults with charge-off > 0: {(c[yte == 1] > 0).mean():.3f} | "
                  f"non-defaults with charge-off > 0: {(c[yte == 0] > 0).mean():.3f}")

# Chunk D2: default $ avoided at a fixed decline rate, per $100M lent (frozen tuned preds)
with open("optionB_tuned_results.pkl", "rb") as f:
    tr = pickle.load(f)["results"]

rows = []
for name in ["high", "low"]:
    r = tr[name]
    y = r["y"].values
    m = df.loc[r["y"].index]
    amt = m[ga].values
    loss = np.where(y == 1, m[co].fillna(0).values, 0.0)     # 36-month charge-offs only
    scale = 1e8 / amt.sum()                                  # per $100M lent
    print(f"\n{name}: ${amt.sum() / 1e9:.2f}B lent in test | 3-yr charge-offs "
          f"${loss.sum() * scale / 1e6:.2f}M per $100M")
    for frac in [0.05, 0.10]:
        k = int(round(frac * len(y)))
        for mdl in ["probit", "rf", "xgb"]:
            top = np.argsort(-r[mdl], kind="stable")[:k]     # model's riskiest k loans
            rows.append({"regime": name, "decline": f"{int(frac * 100)}%", "model": mdl,
                         "defaults_caught_%": 100 * y[top].sum() / y.sum(),
                         "loss_avoided_$M": loss[top].sum() * scale / 1e6,
                         "loss_avoided_%": 100 * loss[top].sum() / loss.sum(),
                         "good_declined_$M": amt[top][y[top] == 0].sum() * scale / 1e6})

res = pd.DataFrame(rows)
res.to_csv("output/dollars_by_model.csv", index=False)
pd.set_option("display.width", 200)
print(res.round(2).to_string(index=False))

# Chunk D3: paired bootstrap, ML - Probit loss avoided ($k per $100M lent)
rng = np.random.default_rng(42)
B, FRACS = 1000, [0.05, 0.10]

def avoided(p, loss, amt, frac):
    k = int(round(frac * len(p)))
    top = np.argpartition(-p, k)[:k]                      # riskiest k loans
    return loss[top].sum() / amt.sum() * 1e5              # $k per $100M

data = {}
for name in ["high", "low"]:
    r = tr[name]
    m = df.loc[r["y"].index]
    y = r["y"].values
    data[name] = (m[ga].values, np.where(y == 1, m[co].fillna(0).values, 0.0),
                  {k: np.asarray(r[k]) for k in ["probit", "rf", "xgb"]})

boot = {(n, f, k): [] for n in data for f in FRACS for k in ["rf", "xgb"]}
for b in range(B):
    for name, (amt, loss, p) in data.items():
        idx = rng.integers(0, len(amt), len(amt))
        a, l = amt[idx], loss[idx]
        for f in FRACS:
            base = avoided(p["probit"][idx], l, a, f)
            for k in ["rf", "xgb"]:
                boot[(name, f, k)].append(avoided(p[k][idx], l, a, f) - base)

for k in ["rf", "xgb"]:
    for f in FRACS:
        pt, arr = {}, {}
        for name, (amt, loss, p) in data.items():
            pt[name] = avoided(p[k], loss, amt, f) - avoided(p["probit"], loss, amt, f)
            arr[name] = np.array(boot[(name, f, k)])
        pt["high-low"], arr["high-low"] = pt["high"] - pt["low"], arr["high"] - arr["low"]
        for lab in ["high", "low", "high-low"]:
            lo_ci, hi_ci = np.percentile(arr[lab], [2.5, 97.5])
            print(f"{k.upper():3s}-P {int(f * 100):>2d}% {lab:8s} {pt[lab]:+6.1f}k "
                  f"[{lo_ci:+6.1f}, {hi_ci:+6.1f}]  share<=0 {(arr[lab] <= 0).mean():.3f}")

with open("dollars_boot.pkl", "wb") as f:
    pickle.dump({"boot": boot, "B": B, "seed": 42}, f)
print("saved dollars_boot.pkl")