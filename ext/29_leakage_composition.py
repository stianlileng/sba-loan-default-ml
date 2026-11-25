"""Phase 7b and 7e: leakage audit, and what the low regime is actually made of.

7b  Leakage audit. The paper drops `term` because the SBA rewrites TermInMonths
    after modification or charge-off. A referee will ask why only that field.
    This produces:
      - a field-by-field table over all 42 FOIA columns: used in the model or
        not, whether the value is fixed at origination, and the reasoning
      - a demonstration of the term leakage, so the paper's claim is evidenced
        rather than asserted: term alone as a predictor, and term's distribution
        by default status
      - leave-one-feature-out test AUCs for every model feature, which is the
        hard check pre-registered for the suspect fields

    Note on evidence: the three FOIA files are disjoint by fiscal year, so the
    planned cross-vintage comparison of the same loan is not possible with this
    data. That part of PREREG 7b cannot be done and is reported as not done,
    rather than quietly replaced.

7e  Regime composition. The low regime pools 2009-15 with 2020-21, and 2020-21
    ran under CARES Act fee waivers. The paper's own robustness spec drops 2009,
    2020 and 2021, and that is exactly where high-minus-low turns significant.
    This checks whether 2020-21 behaves like 2009-15 or like its own thing:
    composition by year, and per-year test AUC inside the low regime.

Writes ext/output/phase7_leak_*.csv and phase7_comp_*.csv.
"""
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ext_common as ec

warnings.filterwarnings("ignore")

SEED = 42
OUT = ec.OUT

# Field classification. "origination" = set when the loan is approved and not
# revised afterwards. "revisable" = the SBA can rewrite it after origination.
# "outcome" = it IS the outcome or part of it. Based on the SBA 7(a) FOIA data
# dictionary and on what the field means; the empirical checks below back up the
# calls that matter for the model.
FIELDS = {
    "AsOfDate": ("metadata", "file vintage stamp, same for every row"),
    "Program": ("origination", "which SBA program made the loan"),
    "LocationID": ("origination", "identifier"),
    "BorrName": ("origination", "borrower name"),
    "BorrStreet": ("origination", "borrower address at approval"),
    "BorrCity": ("origination", "borrower address at approval"),
    "BorrState": ("origination", "borrower address at approval"),
    "BorrZip": ("origination", "borrower address at approval"),
    "BankName": ("origination", "lender of record at approval; used for phase 4b clustering"),
    "BankFDICNumber": ("origination", "lender id; used for phase 4b clustering"),
    "BankNCUANumber": ("origination", "credit union id"),
    "BankStreet": ("origination", "lender address"),
    "BankCity": ("origination", "lender address"),
    "BankState": ("origination", "lender address"),
    "BankZip": ("origination", "lender address"),
    "GrossApproval": ("origination", "approved amount; model uses log of it"),
    "SBAGuaranteedApproval": ("origination", "guaranteed amount; model uses the share"),
    "ApprovalDate": ("origination", "defines the regime and the 36-month window"),
    "ApprovalFY": ("origination", "fiscal year of approval"),
    "FirstDisbursementDate": ("post-approval", "occurs after approval but before any default; not used"),
    "ProcessingMethod": ("origination", "program/processing track at approval; model uses it"),
    "InitialInterestRate": ("origination", "rate at origination, as the name says; model uses it"),
    "FixedorVariableInterestInd": ("origination", "rate type at origination; model uses it"),
    "TermInMonths": ("REVISABLE", "rewritten on modification or charge-off; DROPPED, see demo below"),
    "NaicsCode": ("origination", "industry at approval; model uses 2-digit"),
    "NaicsDescription": ("origination", "label for NaicsCode"),
    "FranchiseCode": ("origination", "franchise at approval; model uses presence"),
    "FranchiseName": ("origination", "label for FranchiseCode"),
    "ProjectCounty": ("origination", "project location at approval"),
    "ProjectState": ("origination", "project location; model uses census division"),
    "SBADistrictOffice": ("origination", "servicing office at approval"),
    "CongressionalDistrict": ("origination", "geography at approval"),
    "BusinessType": ("origination", "legal form at approval; model uses corporation flag"),
    "BusinessAge": ("origination", "age bucket at approval; model uses 4 groups"),
    "LoanStatus": ("outcome", "current status, including CHGOFF; not a feature"),
    "PaidInFullDate": ("outcome", "realised after origination; not a feature"),
    "ChargeOffDate": ("outcome", "defines default_3yr"),
    "GrossChargeOffAmount": ("outcome", "loss size; used only for the dollar table"),
    "RevolverStatus": ("origination", "revolving structure at approval; model uses it"),
    "JobsSupported": ("origination", "lender estimate at application; model uses it"),
    "CollateralInd": ("origination", "secured or not at approval; model uses it"),
    "SoldSecMrktInd": ("REVISABLE", "whether the loan was later sold on the secondary market; NOT used, and must not be"),
}


def main():
    logf = open(OUT / "phase7_leak_run.log", "w")

    def log(s=""):
        print(s, flush=True)
        logf.write(str(s) + "\n")
        logf.flush()

    ec.write_env("phase7_leak_env.json")
    log("--- rebuild and verify against frozen split ---")
    X, y, meta = ec.build_frame()
    X_train, X_test, y_train, y_test = ec.verify_against_frozen(X, y, meta)
    sets = ec.option_b_sets(X_train, y_train, X_test, y_test, meta)
    rf_leaf, xgb_par = ec.tuned_params()

    # ---------------- 7b field table ----------------
    used = set()
    for c in X.columns:
        used.add(c)
    mapping = {
        "GrossApproval": "log_loan_amt", "SBAGuaranteedApproval": "guar_share",
        "InitialInterestRate": "rate", "JobsSupported": "jobs",
        "FixedorVariableInterestInd": "variable_rate", "BusinessType": "corporation",
        "CollateralInd": "collateral", "RevolverStatus": "revolver",
        "FranchiseCode": "franchise", "BusinessAge": "business_age_*",
        "NaicsCode": "industry_*", "ProjectState": "division_*",
        "ProcessingMethod": "processing_*", "TermInMonths": "(dropped: leakage)",
    }
    rows = []
    for f, (kind, note) in FIELDS.items():
        rows.append({"foia_field": f, "classification": kind,
                     "model_feature": mapping.get(f, ""),
                     "used_in_model": bool(mapping.get(f)) and "dropped" not in mapping.get(f, ""),
                     "note": note})
    ft = pd.DataFrame(rows)
    ft.to_csv(OUT / "phase7_leak_field_audit.csv", index=False)
    log(f"\n7b field audit: {len(ft)} fields | "
        f"{int(ft.used_in_model.sum())} used as features | "
        f"{int((ft.classification == 'REVISABLE').sum())} flagged revisable | "
        f"{int((ft.classification == 'outcome').sum())} outcome fields")
    log(ft[ft.classification.isin(["REVISABLE", "outcome", "post-approval"])]
        [["foia_field", "classification", "used_in_model", "note"]].to_string(index=False))

    # ---------------- 7b term leakage demonstration ----------------
    log(f"\n{'=' * 90}\n7b  demonstrating the term leakage")
    trows = []
    for r in ["high", "low"]:
        Xtr, ytr, Xte, yte = sets[r]
        term_te = pd.to_numeric(meta.loc[Xte.index, "term"], errors="coerce")
        ok = term_te.notna()
        auc_term = ec.auc_rank(np.asarray(yte)[ok.to_numpy()],
                               -term_te[ok].to_numpy())      # shorter term = riskier
        d = pd.DataFrame({"term": term_te, "y": np.asarray(yte)})
        q = d.groupby("y")["term"].describe()[["mean", "25%", "50%", "75%"]]
        trows.append({"regime": r, "auc_term_alone": auc_term,
                      "mean_term_nondefault": q.loc[0, "mean"],
                      "mean_term_default": q.loc[1, "mean"],
                      "median_term_nondefault": q.loc[0, "50%"],
                      "median_term_default": q.loc[1, "50%"]})
        log(f"  {r}: AUC of term alone (sign-flipped) {auc_term:.4f} | "
            f"mean term non-default {q.loc[0, 'mean']:.1f} mo vs default "
            f"{q.loc[1, 'mean']:.1f} mo")
    pd.DataFrame(trows).to_csv(OUT / "phase7_leak_term_demo.csv", index=False)
    log("  a single origination-time field should not reach this AUC on its own;")
    log("  the gap in mean term by default status is the rewrite showing through.")

    # ---------------- 7b leave-one-feature-out ----------------
    log(f"\n{'=' * 90}\n7b  leave-one-feature-out test AUC (Probit and RF)")
    GROUPS = {"log_loan_amt": ["log_loan_amt"], "guar_share": ["guar_share"],
              "rate": ["rate"], "jobs": ["jobs"], "variable_rate": ["variable_rate"],
              "corporation": ["corporation"], "collateral": ["collateral"],
              "revolver": ["revolver"], "franchise": ["franchise"]}
    lrows = []
    for r in ["high", "low"]:
        Xtr, ytr, Xte, yte = sets[r]
        for pref in ["business_age", "industry", "division", "processing"]:
            GROUPS[pref] = [c for c in Xtr.columns if c.startswith(pref + "_")]
        base_p = ec.auc_rank(yte, _probit(Xtr, ytr, Xte))
        base_rf = ec.auc_rank(yte, _rf(Xtr, ytr, Xte, rf_leaf[r]))
        log(f"\n  {r}: full Probit {base_p:.4f} | full RF {base_rf:.4f}")
        for g, cols in GROUPS.items():
            cols = [c for c in cols if c in Xtr.columns]
            if not cols:
                continue
            keep = [c for c in Xtr.columns if c not in cols]
            ap = ec.auc_rank(yte, _probit(Xtr[keep], ytr, Xte[keep]))
            ar = ec.auc_rank(yte, _rf(Xtr[keep], ytr, Xte[keep], rf_leaf[r]))
            lrows.append({"regime": r, "dropped": g, "n_cols": len(cols),
                          "probit_auc": ap, "probit_delta": ap - base_p,
                          "rf_auc": ar, "rf_delta": ar - base_rf})
            log(f"    drop {g:14s} Probit {ap:.4f} ({ap - base_p:+.4f})  "
                f"RF {ar:.4f} ({ar - base_rf:+.4f})")
    pd.DataFrame(lrows).to_csv(OUT / "phase7_leak_leave_one_out.csv", index=False)

    # ---------------- 7e composition ----------------
    log(f"\n{'=' * 90}\n7e  what the low regime is made of")
    # one frame: regime/year labels from meta, feature values from X, outcome from y
    m = pd.DataFrame({
        "regime": meta["regime"],
        "approval_year": meta["approval_year"],
        "processingmethod": meta["processingmethod"].astype(str).str.strip(),
        "loanstatus": meta["loanstatus"].astype(str).str.strip(),
        "y": y,
        "gross": pd.to_numeric(meta["grossapproval"].astype(str)
                               .str.replace(r"[$,]", "", regex=True), errors="coerce"),
        "guar_share": X["guar_share"],
        "rate": X["rate"],
        "variable_rate": X["variable_rate"],
        "log_loan_amt": X["log_loan_amt"],
    })
    m = m[m["regime"].isin(["high", "low"])]
    comp = m.groupby(["regime", "approval_year"]).agg(
        loans=("y", "size"),
        defaults=("y", "sum"),
        default_rate_pct=("y", lambda s: round(100 * s.mean(), 2)),
        median_loan=("gross", "median"),
        mean_guar_share=("guar_share", "mean"),
        mean_rate=("rate", "mean"),
        variable_pct=("variable_rate", "mean"),
    )
    comp["mean_guar_share"] = comp["mean_guar_share"].round(4)
    comp["mean_rate"] = comp["mean_rate"].round(2)
    comp["variable_pct"] = (100 * comp["variable_pct"]).round(1)
    comp.to_csv(OUT / "phase7_comp_by_year.csv")
    log("\ncomposition by regime and approval year")
    log(comp.to_string())

    for col in ["processingmethod", "loanstatus"]:
        t = pd.crosstab(m[col], m["approval_year"])
        t.to_csv(OUT / f"phase7_comp_{col}_by_year.csv")
        log(f"\n{col} by approval year (counts)")
        log(t.to_string())

    # per-year AUC inside the low regime, frozen low-trained models
    log(f"\n{'=' * 90}\nper-year test AUC inside the low regime (frozen low-trained models)")
    with open(ec.ROOT / "optionB_tuned_results.pkl", "rb") as f:
        tuned = pickle.load(f)["results"]
    idx = tuned["low"]["y"].index
    yl = np.asarray(tuned["low"]["y"])
    yr = meta.loc[idx, "approval_year"].to_numpy()
    prows = []
    for year in sorted(pd.unique(yr)):
        sel = yr == year
        if yl[sel].sum() < 10:
            log(f"  {year}: only {int(yl[sel].sum())} defaults, skipped")
            continue
        rec = {"approval_year": int(year), "loans": int(sel.sum()),
               "defaults": int(yl[sel].sum())}
        for k in ["probit", "rf", "xgb"]:
            rec[k] = ec.auc_rank(yl[sel], np.asarray(tuned["low"][k])[sel])
        rec["rf_minus_probit"] = rec["rf"] - rec["probit"]
        rec["xgb_minus_probit"] = rec["xgb"] - rec["probit"]
        prows.append(rec)
        log(f"  {int(year)}: {int(sel.sum()):>6,} loans {int(yl[sel].sum()):>4} def | "
            f"Probit {rec['probit']:.4f} RF {rec['rf']:.4f} XGB {rec['xgb']:.4f} | "
            f"RF-P {rec['rf_minus_probit']:+.4f}")
    pd.DataFrame(prows).to_csv(OUT / "phase7_comp_low_auc_by_year.csv", index=False)
    log("\nwrote ext/output/phase7_leak_*, phase7_comp_*")
    logf.close()


def _probit(Xtr, ytr, Xte):
    keep = [c for c in Xtr.columns if Xtr[c].nunique() > 1]
    m = sm.Probit(ytr, sm.add_constant(Xtr[keep].astype(float))).fit(disp=0, maxiter=200)
    return np.asarray(m.predict(sm.add_constant(Xte[keep].astype(float), has_constant="add")))


def _rf(Xtr, ytr, Xte, leaf):
    m = RandomForestClassifier(n_estimators=200, min_samples_leaf=leaf,
                               max_features="sqrt", class_weight="balanced",
                               n_jobs=-1, random_state=SEED).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


if __name__ == "__main__":
    main()
