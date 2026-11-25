# Pre-registration for the ECON 675 extensions (phases 1 to 5)

Written 2026-11-24, before any extension model was run. The baseline pipeline (scripts 01 to 16) was
rerun first and reproduced the frozen numbers. Tag `baseline`, branch `extensions`.

Ground rules I am holding myself to:

1. Everything here is fixed before I look at any extension result.
2. Tuning and model choice use 5-fold CV on the training set only. The test set is scored once.
3. I report every number I compute, including the ones that make the paper look worse.
4. Nothing in `output/` or scripts 01 to 16 gets touched. New code is `ext/2x_*.py`, new results go in `ext/output/`.
5. Seed is 42 unless a phase says otherwise.

If I deviate from this file, the deviation gets written into `ext/RESULTS.md` with the reason.

---

## 0. Shared setup

### Data and samples

All phases start from `sba7a_clean.csv` (written by `01_load_and_check.py`) and the frozen split in
`model_data.pkl` (written by `03_models.py`). No reload or reclean of the raw FOIA CSVs except in
phase 3, which needs approval years 2004 to 2008 that the main sample drops.

Frozen samples I am matching (from CLAUDE.md):

| sample | loans | defaults |
|---|---|---|
| model sample | 445,952 | |
| high test | 18,973 | 484 |
| low test | 114,813 | 1,911 |
| high train | 44,270 | |
| low train (size-matched) | 44,270 | |

### Base feature set

Exactly the paper's. Four numeric: `log_loan_amt`, `guar_share`, `rate`, `jobs`. Five binary:
`variable_rate`, `corporation`, `collateral`, `revolver`, `franchise`. Four categoricals as
drop-first dummies: `business_age`, `industry` (2-digit NAICS, rare lumped), `division` (9 census
divisions plus other), `processing`.

`term` stays dropped everywhere. The SBA rewrites `TermInMonths` after modification or charge-off,
so it leaks the outcome.

In the high regime I keep the paper's separation fix (`fix_high`): `processing_Working Capital
CAPLine` folded into `processing_other`, `business_age_unanswered` dropped. So the high and low
design matrices differ by two columns. That asymmetry is the paper's, and I keep it so the
comparison is apples to apples.

### ML models held fixed

RF and XGB use the paper's tuned settings from `output/tuned_params.json`:

- RF: 200 trees, `max_features="sqrt"`, `class_weight="balanced"`, `min_samples_leaf` 50 (high) / 200 (low).
- XGB: `subsample=0.8`, `colsample_bytree=0.8`, `scale_pos_weight` = negatives/positives, depth 2,
  200 trees, lr 0.1 (high) / 0.03 (low).

### Bootstrap

Same as `07_tuned.py`: B = 1,000, `np.random.default_rng(42)`, percentile CI at 2.5 and 97.5.
The resampling indices get drawn in the same order the paper draws them (loop over draws on the
outside, regimes high then low on the inside) so the draws are literally the same ones. Every model
in a given phase is scored on the same draws, which makes the edges paired. High minus low uses the
elementwise difference of the two regimes' draws.

Check on this: I must be able to reproduce the frozen RF minus Probit CI, high +0.020 [0.011, 0.029],
with my own bootstrap code. If I cannot, my bootstrap is wrong and I fix it before reporting anything.

### Self-checks required in every phase

- Rebuild the design matrix from `sba7a_clean.csv` and assert it reproduces `model_data.pkl` exactly
  (same row index, same columns, same values) before using it for anything.
- Recompute each headline AUC a second way (`sklearn.roc_auc_score` and a rank based Mann-Whitney
  calculation) and assert they agree to 1e-10.
- Assert no test row ever appears in any training set or CV fold.
- Write platform, Python version and library versions next to every result table.

---

## 1. Stronger benchmark

The worry: the paper's Probit is linear in the index, so maybe RF and XGB only win because the Probit
cannot bend. If a flexible linear index model closes the gap, the paper's claim weakens.

### Models (all on the same train/test sets as the paper)

**B0. Base Probit.** The paper's benchmark, recomputed, as the anchor.

**B1. Flexible Probit.** Replace the linear `rate` and `log_loan_amt` with cubic B-spline bases, and
add three interactions:

- `B_rate` x `variable_rate`
- `B_rate` x `log_loan_amt`
- `B_lla` x `collateral`

`B_rate` is the spline basis for `rate` with `df` columns, `B_lla` the basis for `log_loan_amt`. One
common `df` for both variables, picked from {3, 4, 5, 6}. Degree 3, interior knots at quantiles of
the training data, no intercept column. Extra columns = 5 x `df`, and the two linear terms come out.
All other base features stay in, linear.

Knots are fit on training rows only. Inside CV, knots are fit on the CV-train fold only. This matters
and I assert it.

**B2. Plain Logit** on the same expanded feature set as B1.

**B3. L2-penalized Logit** on the same expanded set. `sklearn.linear_model.LogisticRegression`,
`penalty="l2"`, `solver="lbfgs"`, `max_iter=5000`, `class_weight=None`, features standardized (scaler
fit on the CV-train fold only). `C` from `np.logspace(-4, 2, 13)`.

### Selection rules, all on training data only

- `df` for B1: 5-fold stratified CV (shuffle, `random_state=42`), pick the `df` with the highest mean
  CV AUC, per regime. I also report the 1-SE pick (smallest `df` within one standard error of the
  best) as a sensitivity, because that is the rule `06_tune.py` used for RF and XGB.
- `C` for B3: same CV, highest mean CV AUC.
- **Best linear index** per regime = whichever of B0, B1, B2, B3 has the highest mean 5-fold CV AUC on
  that regime's training set. Picked on CV, never on test.

### What gets reported

Test AUC for B0, B1, B2, B3, RF, XGB in each regime. Edges RF minus each benchmark and XGB minus each
benchmark, for high, for low, and high minus low, each with the paired bootstrap CI. Plus the CV AUC
table that drove the picks.

### Pre-specified primary outcome

RF minus best-linear-index AUC in the high regime, and the high minus low difference in that edge.

### Decision rule

- ML still beats the best linear index if that high regime edge has a 95% CI excluding 0.
- The regime story survives if the high minus low difference stays positive with a CI excluding 0.
- If the edge shrinks but stays positive with a CI excluding 0, I say the edge is smaller than the
  paper claims and give the new number.
- If the CI covers 0, I say the paper's claim does not survive a flexible benchmark. That is a
  reportable result, not a bug to hunt down.

### Failure handling, fixed now

Spline interactions on 44,270 rows with roughly 1,100 defaults may not converge. If statsmodels
reports `converged=False`, or any absolute coefficient exceeds 20, or the Hessian is singular, I:

1. Record the failure in the results file.
2. Drop training-set constant columns and columns that perfectly separate, then refit once.
3. If it still fails, report B1 or B2 as non-convergent and treat B3 (penalized, always converges) as
   the best linear index.

I am not going to quietly swap in whichever model happens to look worse.

---

## 2. Randomness

The worry: the paper's edge comes from one lucky seed 42 split.

20 seeds: `[42, 1, 2, 3, ..., 19]`. For each seed `s`, redo the whole chain with `random_state=s`:
the 70/30 stratified train/test split, the size-matched low draw, and the RF and XGB fits. So `s`
replaces 42 everywhere, including the model seeds. The regime definitions and the feature build do
not change.

Hyperparameters held fixed at the paper's tuned values. Spline `df` held fixed at the phase 1 CV pick
per regime.

Models per seed: base Probit, flexible Probit, RF, XGB.

Retune check: on seeds `[42, 1, 2]` I rerun the full `06_tune.py` grids (RF `min_samples_leaf` in
{10, 25, 50, 100, 200} with the 1-SE rule, XGB depth x lr x trees with the 1-SE rule) and the spline
`df` CV, and report whether the picks move. If they move a lot, the fixed-hyperparameter results in
this phase are weaker than they look and I say so.

### Reported

Per edge (RF minus Probit, XGB minus Probit, RF minus FlexProbit, XGB minus FlexProbit), for high,
low, and high minus low: mean, SD, min, max across the 20 seeds, and how many of the 20 are positive.
Also the raw per-seed AUCs so nothing is hidden. Platform and library versions go in the output.

No CI here. The spread across seeds is the quantity of interest, and stacking a bootstrap on top of
it would just confuse the two sources of noise.

---

## 3. Second high-rate episode

### Step 3a, diagnostics only, no modeling

On approval years 2004 to 2008, straight from the raw FOIA files, I check:

- `InitialInterestRate` percent missing by approval year and by month, and its percentiles.
- Share below 3.25. The paper's `rate >= 3.25` filter was built for the 2009 to 2015 prime floor, so
  it may mean something different in 2004 to 2008. I report what it would drop.
- `FixedorVariableInterestInd` value counts by year, and the unknown share.
- `BusinessAge` labels by year, and the share that `AGE_MAP` in `03_models.py` does not cover.
- `ProcessingMethod` codes by year, next to the 2009-15 and 2022-23 code mixes.
- `LoanStatus` codes, loan counts, default counts and default rates by year.
- Full 36-month window check (trivially fine for 2004 to 2008, but I verify it).

### Step 3b, propose a window, then stop

From the diagnostics and the fed funds path I propose a high-rate window for the 2004 to 2006 hiking
cycle, append it to this file, and **stop for Stian's approval before fitting anything**.

Criteria I will argue the window against, written down now so the proposal is not post hoc:

- Mirrors what the 2022-23 window is: the hiking phase itself, not the plateau after it.
- Every loan has a full 36-month window as of 2026-06-30.
- `InitialInterestRate` missingness low enough to leave a usable sample.
- Fixed versus variable labeled for most loans.
- Business-age labels mappable to the paper's four groups, or an explicit extra group if not.
- Enough defaults to estimate anything. I state the default count before claiming any result.

### Step 3c, after approval only

Same models and same tuning rules as phase 1 (CV on train only), then:

- Within episode: train and test inside the 2004-06 episode.
- Pooled: both high-rate episodes together.
- Cross-episode transfer: train on 2004-06 and test on 2022-23, and the reverse.

Pre-specified read: if the ML edge shows up in 2004-06 too, the paper's regime story gets stronger.
If it does not, the paper's high-rate result is one episode and I say the evidence is thin.

---

## 4. Better validation

The worry: a random 70/30 split lets a model learn from loans approved right next to the test loans,
and from the same lenders. A random split flatters any model that picks up local or lender patterns.

### 4a. Time split

Within each regime separately: sort by `approvaldate`, earliest 70 percent of loans to train, latest
30 percent to test. Stable sort, ties broken by row index, so the split is deterministic.

The low regime train set is still size-matched to the high regime train set, stratified on default,
`random_state=42`, drawn from the low time-train block only.

Note the low regime is two disjoint blocks (2009-15 and 2020-21), so its time split puts most of
2020-21 in test. I report exactly which dates land where instead of hiding it.

### 4b. Lender split

`lender_id` = `bankfdicnumber` as a string when present and non-blank, else `"NAME:" + bankname`
uppercased and stripped, else `"UNKNOWN"`. I report how many loans land in `UNKNOWN` and treat it as
one group, flagged.

Split with `GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)` on `lender_id`, within
each regime. I report the realized loan shares, which will not be exactly 70/30.

### CIs for 4b

Cluster bootstrap by lender: resample lenders with replacement, B = 1,000, seed 42, pool their loans,
recompute AUC. The resampled n varies by draw, so I report the median resampled n. If a draw has zero
defaults it is discarded, and I report how many were discarded.

### Hyperparameters

Primary: the paper's frozen tuned values, so the only thing changing versus the paper is the split.
Secondary: retuned by CV on each new training set. If the two disagree, I report both.

### Reported

AUC and edges for base Probit, flexible Probit, RF, XGB under both splits, side by side with the
paper's random-split edges.

Pre-specified read: if the edges shrink under the time or lender split, the paper's edges are partly
an artifact of random splitting, and the headline numbers need a caveat.

---

## 5. Other metrics

### 5a. Metrics beyond AUC

For every model in each regime: Brier score, log loss, PR-AUC (average precision), and a calibration
curve with 10 quantile bins. Plus calibration intercept and slope from a logistic recalibration of
the predictions, and expected calibration error.

RF and XGB use class weighting, so they predict roughly 44 percent default against a true rate near
2.5 percent. Their Brier and log loss will be terrible, and that is expected, not a finding. The
finding is whether they are still better after calibration.

### 5b. Calibrated versions

Platt (sigmoid) and isotonic, fit on the training set only via 5-fold out-of-fold predictions
(`CalibratedClassifierCV(cv=5)` for RF and XGB, the same out-of-fold scheme hand-rolled for the
Probit). Report the same metric set for calibrated and uncalibrated.

Platt is monotone so AUC should not move. Isotonic can move it slightly through ties. I report AUC for
both as a check that nothing else changed.

### 5c. Real dollars

Redo the `12_dollars.py` logic in real terms. Deflate `grossapproval` by CPI at approval month and
`grosschargeoffamount` by CPI at charge-off month, with the approval-month deflator for both as a
variant. Base period 2026-06 to match the data as-of date.

**Needs a download.** CPI series `CPIAUCNS` (not seasonally adjusted, monthly) from FRED. I ask Stian
before downloading, and I say what and why first.

### 5d. Optional, only if time

State-level unemployment by `projectstate` and approval month, to test whether the region shift in the
SHAP shares survives controlling for local labor markets. Needs a FRED or BLS download, so I ask
first.

---

## 6. What I will not do

- No tuning, model selection, threshold choice or feature choice on test data.
- No reporting of only the specifications that look good.
- No overwriting `output/` or editing scripts 01 to 16.
- No causal language. These are prediction models.
- No quiet rerun with a different seed because the first one was inconvenient.
