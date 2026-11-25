# 13_tables.py  Chunk F1: appendix Probit AME table from frozen 09 output (no refit)
import pandas as pd

w = pd.read_csv("output/ame_by_regime.csv", index_col="feature")

hide = (w.index.str.startswith(("processing_", "industry_", "division_"))
        | w.index.isin(["guar_share", "revolver"]))
print(f"hidden rows: {hide.sum()} (program terms + industry/division dummies)")
t = w.loc[~hide]

def cell(ame, p):
    if pd.isna(ame):
        return "n/a"
    stars = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
    return f"{ame:+.2f}{stars}"

out = pd.DataFrame({
    "AME high (pp)": [cell(a, p) for a, p in zip(t["ame_pp_high"], t["p_high"])],
    "AME low (pp)":  [cell(a, p) for a, p in zip(t["ame_pp_low"],  t["p_low"])],
    "1-SD high (pp)": t["std_pp_high"].round(2),
    "1-SD low (pp)":  t["std_pp_low"].round(2),
}, index=t.index)
order = t["std_pp_high"].abs().sort_values(ascending=False, na_position="last").index
out = out.loc[order]

out.to_csv("output/table_ame_appendix.csv")
pd.set_option("display.width", 200)
print(out.to_string())

# 13_tables.py  Chunk F1b: is revolver/collateral tangled with program terms? (descriptive only)
import pickle
import pandas as pd

with open("optionB_results.pkl", "rb") as f:
    sets = pickle.load(f)["sets"]

for name, (Xtr, ytr, Xte, yte) in sets.items():
    prog = [c for c in Xtr.columns if c.startswith("processing_")] + ["guar_share"]
    c = Xtr[prog + ["revolver", "collateral"]].astype(float).corr()
    show = c.loc[prog, ["revolver", "collateral"]].round(2)
    print(f"\n{name}: correlation with program terms (|r| > 0.3 = worth a footnote)")
    print(show[(show.abs() > 0.3).any(axis=1)].to_string() or "  none above 0.3")