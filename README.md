# Predicting SBA 7(a) Loan Default in High-Interest-Rate Environments

## Summary

**Question:** Do machine learning models predict SBA 7(a) loan default better than a Probit, and is the gap bigger when interest rates are high?

**What I found**
- In the paper (445,952 loans), Random Forest beat Probit by about 0.020 AUC in the high-rate period and 0.010 in the low-rate period. The difference between periods was directional but mostly not statistically clear.

**What I tested after the paper**
- In the high-rate period, Random Forest still beat a more flexible Probit (about 0.012 AUC, positive in 20 of 20 splits with matched samples).
- In the low-rate period, the advantage mostly disappeared against the flexible Probit.
- On lenders the model had not seen, Random Forest showed no clear advantage.
- On a model without interest rate, training on 2004-06 and testing on 2022-23 left Random Forest worse than Probit.

These results are about prediction, not causation.

**Tools:** Python, pandas, scikit-learn, XGBoost, statsmodels, SHAP. I used Claude (Anthropic) as an AI assistant on this project.

ECON 675 capstone (Texas A&M). Compares Probit, Random Forest and XGBoost for 3-year default on SBA 7(a) loans,
trained separately for a low-rate regime (2009-15, 2020-21) and a high-rate regime (Mar 2022 - Jun 2023).

## Data
SBA 7(a) FOIA files, as of 2026-06-30, from https://data.sba.gov/dataset/7a-504-foia .
Put the three 7(a) CSVs in `data/` (not included, about 750 MB).

## Run
```
pip install -r requirements.txt
python run_all.py
```
Runs 01 to 16 in order and stops on the first error. About 25 minutes on 2 CPU cores, and about 8 GB of RAM for step 01.

| Step | What it does |
|---|---|
| 01 | Load, clean, build 36-month default flag and regimes |
| 02 | Descriptive tables and figures 1-4 (figure 4 needs internet for the SLOOS series) |
| 03 | Pooled Probit and regime-gap AMEs (midterm design; also saves the train/test split) |
| 05 | Option B: separate size-matched models per regime, untuned |
| 06 | 5-fold CV tuning, 1-SE rule (RF and XGB) |
| 07 | Tuned RF/XGB, AUC and paired bootstrap |
| 08 | Robustness: low regime = 2010-15 |
| 09-11 | Probit AMEs and SHAP shares by regime (RQ3) and seed check |
| 12 | AUC translated into dollars per $100M lent |
| 13-14 | Appendix table and figure 5 |
| 15 | Sample-count checks |
| 16 | Out-of-time check (low-trained models on high-rate loans) |

Random seed is 42 throughout. Prediction, not causation: AMEs and SHAP show what the models rely on.

## Known caveat
XGBoost uses row/column subsampling, and its random draws differ across operating systems, so XGBoost numbers can differ in the third decimal between machines (Probit and Random Forest reproduce exactly).

## Extensions (`ext/`)

Work done after the class paper, aimed at publication. Nothing in `ext/` writes to `output/` or
changes scripts 01 to 16: the paper's frozen results stay exactly as they are. New results go to
`ext/output/`, console output to `logs/ext_*.log`.

The design for every extension was pre-registered in `ext/PREREG.md` before the code ran, including
the decision rules and the three addenda recording where the plan had to change and why.

```
python run_all.py            # must run first, produces the pickles ext/ reads
python ext/run_all_ext.py    # then the extensions, in dependency order
```

`ext/run_all_ext.py --only 21 28` runs a subset; `--keep-going` runs past a failure.

| Script | What it does |
|---|---|
| `ext_common.py` | Shared helpers. Rebuilds the paper's design matrix from `sba7a_clean.csv` and hard-asserts it reproduces `model_data.pkl` before any phase may use it. Also the AUC double-check, the paper-order bootstrap draws, and the matched-sampling helpers. |
| `21_flex_benchmarks.py` | Phase 1. B-spline Probit, plain Logit and L2 Logit against RF and XGB, spline df and penalty by CV on training data only. |
| `22_fair_design.py` | Phase 1F. The fair matched design: both regimes equal on loans, defaults, base rate and feature set, two anchor points, 10 replicate draws, everything retuned per design. |
| `23_seeds.py` | Phase 2. The whole chain over 20 seeds, plus a 3-seed retune check. |
| `24_episode2_diag.py` | Phase 3a. Data quality for approvals 2004 to 2008. |
| `25_validation.py` | Phase 4. Time split and lender split, both matchings, lender-clustered CIs. |
| `26_metrics.py` | Phase 5a/5b. Brier, log loss, PR-AUC, calibration curves, Platt and isotonic. |
| `27_real_dollars.py` | Phase 5c. The dollar table deflated to June 2026 with CPI. |
| `28_inference.py` | Phase 7c/7d/7g. DeLong standard errors and lender-clustered CIs on the paper's own numbers. |
| `29_leakage_composition.py` | Phase 7b/7e. Field-by-field leakage audit and what the low regime is made of. |
| `30_alt_default.py` | Phase 7f. 12, 24 and 36 month default windows. |
| `31_episode2_model.py` | Phase 3-alt. Both high-rate episodes on the feature set that exists in both. |
| `32_fair_seeds.py` | Phase 1F x 2. The fair matched design over 20 split seeds. The headline estimate. |
| `33_local_conditions.py` | Phase 5d. State unemployment against the region shift: does it predict, and does it absorb what `division` is doing? |
| `34_crossgroup.py` | Phase 3-alt cross-group edge differences, from the saved bootstrap CI widths. |
| `35_prauc_ci.py` | Phase 5e. Bootstrap CIs for the PR-AUC gaps, on the paper's own draws. |
| `36_validation_redo.py` | Phase 4R. The retune PREREG section 4 promised, plus a stratified repeated lender split. |

`python ext/run_all_ext.py` runs them in order; `--only` picks a subset and `--keep-going` carries on
past a failure.

Write-ups: `ext/RESULTS.md` (every table, with a plain reading of each, and an "Audit response"
section recording what an adversarial audit of `ext/` found and what changed) and
`ext/CHANGES_TO_PAPER.md` (which claims hold, which need rewording, with section 12 quoting the
manuscript's exact sentences beside proposed replacements). The paper itself is not edited by any of
this; section 12 is written against `Lileng_Stian_Final_Report_v3.docx`.

### Extra data

`27_real_dollars.py` needs `data_ext/fred/CPIAUCNS.csv`, `33_local_conditions.py` needs the 51 state
unemployment series in `data_ext/fred/stateur_1..5.csv` (50 states plus DC, `XXUR`, monthly), and
`31_episode2_model.py` needs the raw FOIA CSVs. `data_ext/` is gitignored. The CPI series is
`https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCNS`; FRED's CSV endpoint caps a request at
12 series, so the state series come in five batches.

Note one gap in the state data: **2025-10 is empty for all 51 states**. It lies outside every
approval window, so no approval-time feature touches it, and `33_local_conditions.py` interpolates it
linearly for the one lookahead feature that reaches it (see PREREG deviation note 1).

### Two things the data will not support

- **No second high-rate episode with the paper's features.** `InitialInterestRate` is 100% missing
  for approvals 2004 to 2007 and 89% missing in 2008. The 2004-06 hiking cycle cannot be modelled
  with `rate` in the specification, so `31_episode2_model.py` compares the two episodes on the
  common no-rate feature set instead, and no-rate numbers are never compared to the paper's.
- **No liquidation-inclusive default flag.** `LoanStatus` takes only PIF, EXEMPT and CHGOFF. A
  48-month window is also unavailable for the high regime, since approvals run to June 2023 and the
  data is as of June 2026.
