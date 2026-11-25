# Predicting SBA 7(a) Loan Default in High-Interest-Rate Environments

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
