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

---

# Addendum, 2026-11-24: phase 7, referee-proofing

Stian approved phases 1 to 5 and asked for anything else that would strengthen the paper. These are
pre-registered the same way, before running. Phase 7 runs after phases 1 to 5.

## 7a. Default-count matching (the one that could change a conclusion)

Found while setting up phase 1. The paper size-matches the two training sets on **loans**, 44,270
each. But the default counts are not matched:

| train set | loans | defaults |
|---|---|---|
| high | 44,270 | 1,129 |
| low (size-matched) | 44,270 | 737 |

The high regime training set has 53 percent more defaults than the low one. ML gains over a linear
index usually grow with the number of minority-class events, so "the edge is bigger in the high
regime" and "the high regime has more defaults to learn from" are confounded in the paper's design.
This is the most serious threat to RQ2 that I can see, and it is cheap to test.

Design: rebuild the low training set by matching on **defaults** instead of loans. Draw from the low
training pool so the low train set has 1,129 defaults, keeping the low regime's own default rate, so
the low train set gets larger in loans (roughly 68,000) while events match. Also run the mirror
version: subsample the high train set down to 737 defaults at the high regime's default rate, so the
high train set shrinks instead. Running both means the result cannot be an artifact of which set got
resized.

Then recompute the RF, XGB, flexible Probit and Probit edges and the high minus low difference, same
bootstrap, same seed.

Pre-specified read:
- If high minus low stays positive and similar, the regime story is not a default-count artifact and
  the paper gets stronger.
- If high minus low shrinks toward zero under event matching, then the paper's RQ2 result is partly
  about event counts, not the rate regime, and the paper needs to say so. I will say so.

## 7b. Leakage audit of every field

The paper drops `term` because the SBA rewrites it after modification or charge-off. That is the
right call, and a referee will ask why only that field. So: a field-by-field table over all 42 FOIA
columns stating whether the value is fixed at origination or can be revised afterwards, the evidence
for the call, and whether it is used in the models.

Evidence used per field: compare the field across the three FOIA vintages where loans overlap, and
check whether its distribution differs between charged-off and still-open loans in a way that only
post-hoc revision would explain. For a hard check on candidates, refit the model with the field
dropped and report the AUC change.

Fields I already consider suspect and will test explicitly: `jobssupported`, `collateralind`,
`revolverstatus`, `franchisecode`, `sbaguaranteedapproval`, `soldsecmrktind`.

## 7c. Permutation test for the high minus low difference

The paper's headline high minus low RF edge is +0.009 with a 95% CI of [-0.0004, 0.021], so it does
not exclude zero, while the 2010-15 robustness version (+0.012 [0.001, 0.024]) does. That pair of
results is fragile and the bootstrap is not the most direct test.

Design: permute the regime label across the pooled test loans 1,000 times, seed 42, holding each
regime's loan count and default count fixed, recompute the high minus low edge each time, and report
where the observed +0.009 falls in that null. Gives a one-number p-value for RQ2.

Pre-specified read: I report the p-value whatever it is. If it is above 0.05 I say the regime
difference is suggestive and not statistically significant, and that the paper should drop any
wording implying it is established.

## 7d. Lender-clustered CIs on the paper's main results

The headline CIs resample loans independently, but loans from the same lender share underwriting, so
the true standard errors are probably wider. Phase 4b builds the lender clustering already, so this
reuses it on the paper's own random split: recompute the frozen RF, XGB and Probit edge CIs with a
lender-clustered bootstrap, B = 1,000, seed 42, and report them next to the iid ones.

Pre-specified read: if the clustered CIs are much wider, the paper's CIs are too narrow and the
headline intervals need replacing.

## 7e. Regime composition, including COVID-era contamination

The low regime pools 2009-15 with 2020-21. 2020-21 SBA lending ran under CARES Act fee waivers and
subsidies, so it may not be a normal low-rate period. The paper's own robustness check drops 2009,
2020 and 2021, and that is exactly where high minus low turns significant, which is suggestive.

Design: a composition table by regime and by year for the `program` field, processing method,
industry mix, loan size and guarantee share, plus the per-year RF, XGB and Probit AUCs inside the low
regime. Report whether 2020-21 behaves like 2009-15 or like its own thing.

Pre-specified read: if 2020-21 is an outlier, say plainly that the main low regime is a mix of two
different lending environments and that the 2010-15 robustness spec is the cleaner comparison.

## 7f. Alternative default definitions

Charge-off within 36 months is administrative and lagged. Re-run the headline edges with the default
flag at 24 and 48 months, and with a version that also counts loans whose `loanstatus` indicates
liquidation without a charge-off date yet. Report all of them. No new tuning: frozen hyperparameters.

## 7g. DeLong variance as a second inference method

Alongside the bootstrap, report DeLong standard errors for each paired AUC difference on the test
sets. Cheap, analytic, standard in the ROC literature, and an independent check that the bootstrap
CIs are not an artifact of the resampling code.

## What phase 7 will not do

No change to the paper's frozen numbers, and no reporting of only the checks that pass. Each of 7a
to 7g gets reported with its result, including results that weaken the paper.

---

# Addendum 2, 2026-11-24: the fair design becomes the primary comparison

Stian's instruction: run it the best way that is comparable, with no side having more data, so
comparability is not a worry. That promotes what was phase 7a into the main design, and widens it.

Everything below replaces phase 7a. Phases 1 to 5 still run on the paper's design too, because the
paper's published numbers have to stay comparable to something, but the **fair design is the one the
headline conclusions get read off**.

## Four asymmetries in the paper's design

Found while building phase 1:

1. **Defaults are not matched.** Train sets are matched on loans (44,270 each) but hold 1,129
   defaults (high) against 737 (low). ML gains over a linear index grow with minority-class events,
   so "bigger edge in the high regime" is confounded with "more events in the high regime".
2. **Base rates are not matched.** 2.55 percent high against 1.66 percent low in train.
3. **Feature sets are not the same.** The high regime runs 47 columns because of the `fix_high`
   separation fix, the low regime runs 49. The regimes are literally different specifications.
4. **Test precision is not matched.** High test is 18,973 loans / 484 defaults, low test is
   114,813 / 1,911. The low edge is estimated far more precisely, so the high minus low difference
   mixes a real difference with a precision difference.

## The fair design

**Common feature set.** Both regimes use the same 47-column specification, the `fix_high` columns
applied to high and low alike. Identical specification in both regimes. Cost: the low regime loses
the `business_age_unanswered` dummy and one processing distinction, so I also report the 49-column
low fit as a sensitivity and state what it changes.

**Matched training sets.** Equal loans, equal defaults and therefore equal base rate in both
regimes. Run at both anchor points so nothing depends on which side got resized:

| design | loans per regime | defaults per regime | base rate |
|---|---|---|---|
| F-high | 44,270 | 1,129 | 2.55% |
| F-low | 44,270 | 737 | 1.66% |

F-high keeps the high train set as the paper has it and enriches the low draw to 1,129 defaults.
F-low keeps the low event count and thins the high train set to 737 defaults. Both draws are
stratified and drawn from the regime's own training pool only, so no test row is ever touched.

**Replicate draws.** Each matched draw is random, so a single draw could be lucky. Every matched
design is run over R = 10 replicate draws, seeds 0 to 9, and I report mean, SD, min and max across
replicates, not one number. Hyperparameters are tuned once per (design, regime) on replicate 0 and
then held fixed across replicates, the same way the paper tunes once.

**Matched test sets.** Reported two ways:
- Full test sets, as the paper does. Unbiased, maximum precision, but unequal precision by regime.
- Test sets matched on loans and defaults, low thinned to 18,973 loans / 484 defaults, over the same
  R = 10 replicates, so both regimes' edges carry equal precision. This is the one the high minus low
  difference gets read off.

**Retuning.** Because the training sets change, RF `min_samples_leaf`, the XGB grid, the spline `df`
and the L2 `C` are all retuned per (design, regime) by the same 5-fold CV on training data only, with
the same 1-SE rule `06_tune.py` uses. Reusing the paper's tuned values would import hyperparameters
that were chosen on an unmatched sample, which is exactly the asymmetry being removed.

**Models.** Base Probit, flexible Probit, plain Logit, L2 Logit, RF, XGB. All six see byte-identical
train and test matrices within a replicate.

## Decision rules, fixed now

- Primary: RF minus best-linear-index edge, high and low, and the high minus low difference, under
  F-high with matched test sets, averaged over the 10 replicates.
- The regime story survives if high minus low stays positive under **both** F-high and F-low and in
  the large majority of replicates.
- If high minus low collapses toward zero once defaults and base rates are matched, then the paper's
  RQ2 finding is substantially a sample-composition artifact, and I will say that in plain words and
  quantify how much of the original +0.009 it accounts for.
- If it survives, the paper gets a stronger claim than it currently makes, because it will have
  survived a matched-sample test the current draft does not run.

## What stays unchanged

Seed discipline, train-only tuning, the paired bootstrap machinery, the self-checks, and the rule
that every result gets reported including the inconvenient ones.

---

# Addendum 3, 2026-11-24: phase 3 as pre-registered is infeasible, and what replaces it

## The finding

`InitialInterestRate` is not populated in the SBA 7(a) FOIA files before 2008:

| approval year | % missing |
|---|---|
| 2004 | 100.0 |
| 2005 | 100.0 |
| 2006 | 100.0 |
| 2007 | 100.0 |
| 2008 | 89.1 |
| 2009 | 4.2 |
| 2010 to 2024 | 0.0 |

So the 2004-06 hiking cycle cannot be modelled with the paper's feature set. `rate` is the second
most important feature in every model (SHAP 17.6% high, 27.9% low for XGB; 18.6% and 28.6% for RF),
and `variable_rate` depends on the same reporting. There is no second high-rate episode available in
this data. Phase 3b and 3c as written are dead, and no choice of window inside 2004 to 2008 revives
them.

This is reportable in its own right: the paper's regime comparison rests on one high-rate episode
because the data permits only one, not because of a design choice. That belongs in the limitations
section.

## Replacement: phase 3-alt, the common-feature episode comparison

Pre-registered now, before running. The question narrows but stays worth asking: **does the ML edge
show up in a second high-rate episode when both episodes are modelled with the features that exist
in both?**

Design:
- Drop `rate` and `variable_rate` from the feature set. Everything else in the paper's specification
  stays, and the same common 47-column harmonisation applies.
- Episode A: the paper's high window, Mar 2022 to Jun 2023.
- Episode B: a 2004-06 hiking-cycle window, chosen from the phase 3a diagnostics on the criteria
  already written in phase 3b, except the rate-coverage criterion which is now moot.
- Fit a no-rate Probit, flexible Probit, RF and XGB in each episode, matched on loans and defaults
  exactly as the fair design does, with the same train-only tuning.
- Report: the within-episode edges, the pooled-episode edges, and cross-episode transfer both ways.
- Anchor: the same no-rate models on the paper's low regime, so the high-minus-low contrast is
  available on the no-rate feature set too.

Interpretation fixed now:
- The no-rate edges are **not** comparable to the paper's headline numbers, because the feature set
  is smaller. Every no-rate result gets reported against a no-rate baseline on the same episode,
  never against the paper's +0.020.
- If the ML edge replicates in 2004-06 on the common feature set, that is real support for the
  regime story, with the caveat that it is established without the rate variable.
- If it does not replicate, I report that the one-episode result does not generalise.

Business-age labels, processing codes and fixed/variable coverage for 2004-08 are checked first by
phase 3a, and any further field that turns out to be unpopulated in that era gets dropped from both
episodes, symmetrically, and reported.

## Also infeasible: the liquidation variant of phase 7f

`LoanStatus` in these files takes exactly three values: PIF (755,520), EXEMPT (228,782) and CHGOFF
(156,204). There is no liquidation or in-default-but-not-charged-off code, so the pre-registered
"count liquidation as default" variant cannot be built. Reported as not done.

The 48-month default window is also infeasible for the high regime: approvals run to Jun 2023 and
the data is as of 2026-06-30, so only loans approved by Jun 2022 have a full 48 months. Phase 7f
therefore runs 12, 24 and 36 month windows, and states the 48-month restriction with counts instead
of quietly using a shorter window.

---

# Addendum 4, 2026-11-24: a prevalence screen for the episode comparison

Written before phase 3-alt ran. The phase 3a diagnostics turned up a second reporting gap beyond the
missing interest rate.

## The finding

All the no-rate features are populated for 2004-06, so phase 3-alt is viable: the Jul 2004 to Jun
2006 window leaves 168,182 loans and 10,150 defaults (6.04%) after the no-rate filters, against
63,857 loans and 1,615 defaults (2.53%) for the paper's 2022-23 window.

But two binary features have wildly different prevalence across the episodes:

| feature | ep2004 | ep2022 | paper's low regime |
|---|---|---|---|
| `collateral` = Y | **10.85%** | **77.61%** | 73.48% |
| `franchise` present | 5.07% | 13.57% | 8.63% |
| `revolver` = Y | 35.62% | 29.25% | 28.39% |

`collateral` at 11% against 78% is not an economic difference. `CollateralInd` was evidently not
collected or not reported the same way before about 2009, and the paper's own low regime sits at 73%,
right next to 2022-23. Leaving it in would make the episode comparison a comparison of reporting
practice.

`FixedorVariableInterestInd` is the same story and worse: it is ~98.6% missing for 2004-08 (the
paper's filters cut 383,442 loans to 5,553 on that step alone). It is already excluded, since
`variable_rate` was dropped with `rate`.

## The rule, fixed now

For the episode comparison only:

1. Report the prevalence of every binary feature in every episode. No exceptions, no quiet drops.
2. **Drop any binary feature whose prevalence differs by more than 25 percentage points between the
   two episodes**, from both episodes symmetrically, on the grounds that such a gap indicates a
   change in reporting definition rather than in the underlying loans.
3. Flag but keep any feature whose prevalence ratio exceeds 2 without breaching the 25-point rule,
   and report it so a reader can judge.
4. Keep the existing rule that any feature constant inside an episode is dropped from all episodes.

On the numbers above this drops `collateral` (67-point gap) and flags `franchise` (8.5 points, ratio
2.7) without dropping it.

**Provenance note added 2026-11-25.** The prevalence figures quoted above came from an exploratory
run whose output was not saved; `24_episode2_diag.py` computes year-by-year field coverage but not
binary prevalences, so they do not trace to a committed artifact from the time this addendum was
written. The screen that actually ran the next day wrote them to
`ext/output/phase3alt_feature_screen.csv`, which gives 10.844 / 77.612 / 73.483 for `collateral`,
5.075 / 13.569 / 8.637 for `franchise` and 35.605 / 29.254 / 28.391 for `revolver`. Four of the nine
figures above differ from those in the last decimal place. Nothing turns on it: the realised margin
is wide, with the largest kept gap at 21.2 pp and the smallest prevalence-rule drop at 31.3 pp, so
any threshold between 22 and 31 points selects exactly the same columns. Recorded because the
figures were used to justify a pre-registered rule and should have been saved. Found by the `ext/`
audit.

Consequence: with `collateral` gone, the flexible benchmark's `B_lla x collateral` interaction has
nothing to interact with, so for the episode comparison the flexible Probit uses the spline basis on
`log_loan_amt` alone. Stated here so it is not mistaken for the same specification used elsewhere.

## Interpretation, unchanged

No-rate, no-collateral results are compared only against no-rate, no-collateral benchmarks on the
same episode. They are never set against the paper's headline numbers, which have both features.


---

# Addendum 5, 2026-11-25: phase 5d, does local unemployment explain the region shift?

Written and committed before anything in phase 5d runs. The FRED data was already downloaded
(2026-11-24) but no model has touched it.

## The question

The paper reports that Census division gains SHAP importance in the high-rate regime: +2.7 points for
Probit, +6.3 for RF, +5.2 for XGB, which it attributes to higher default rates in the Pacific and
Middle Atlantic divisions. It then states a conjecture it says the data cannot test:

> "if region matters more for predicting default under high rates (see the RQ3 results), that shift
> may reflect regional economic conditions, such as local unemployment, rather than anything about
> the loans themselves. Loan-level data alone can't test this."

With state-level unemployment merged in, it can be tested. Two separable questions:

- **(a) Predictive value.** Does local unemployment improve default prediction at all?
- **(b) Absorption.** Does it take over the work that `division` is doing, and specifically the extra
  work `division` does in the high regime?

A referee will read (b) as the real question. (a) can come out zero and (b) can still be informative.

## Data

`data_ext/fred/stateur_1..5.csv`: 51 monthly series (50 states plus DC), 1976-01 to 2026-10,
downloaded 2026-11-24. Verified before writing this: 51 distinct series, no duplicate columns, and
**zero missing cells** in all three modelling windows (2009-2015, 2020-2021, 2022-03 to 2023-06).

Merge key: `projectstate` x approval year-month.

**Territories.** 4,335 of the 449,155 regime-sample loans (0.965%) are in PR, GU, VI, MP or FM, which
have no state series. Fixed rule: **keep those loans, impute the cross-state median unemployment for
that month, and add a `ur_imputed` indicator.** Dropping them would change the sample and break
comparability with the paper's frozen numbers, which is a worse trade than imputing 1%. A sensitivity
that drops them instead will be reported.

## Features, and the lookahead rule

**All primary features must be observable at approval.** The paper's models use application-time data
only, and a feature measured after approval would not be available in deployment. Three primary
features:

| feature | definition |
|---|---|
| `ur_level` | state unemployment rate in the approval month |
| `ur_rel_med` | `ur_level` minus the cross-state median that month |
| `ur_chg_12m` | `ur_level` minus the same state 12 months before approval |

`ur_rel_med` separates "this state is weak" from "the whole country is weak", which is the part that
could plausibly substitute for a region dummy. `ur_chg_12m` is the local trend. All three use only
information dated at or before the approval month.

**One lookahead variant, clearly labelled.** `ur_chg_fwd36` (state unemployment 36 months after
approval minus at approval) will be run as a single extra arm, reported separately, and described in
RESULTS.md as **not deployable**. It exists only to bound how much of default timing is local
macroeconomics. It is never pooled with the primary results and never quoted as a predictive gain.

## Design

Primary design is **the paper's own**: `ext_common.build_frame`, `split(seed=42)`,
`option_b_sets(seed=42)`, including the `fix_high` column treatment. This is deliberate. Phase 1F
showed the paper's design is not comparable across regimes, but phase 5d's target is the paper's
Figure 5 SHAP decomposition, so it has to sit on the same design to be comparable to it.

Secondary design, AUC only, no SHAP: the **fair matched** design (`common_spec`, matched at 1,129
events, seed 42), to check that any conclusion is not an artifact of the paper's asymmetry.

Arms, in each regime:

| arm | features |
|---|---|
| `base` | the paper's features (no UR) |
| `ur` | base + the three primary UR features |
| `ur_fwd` | base + the three primary + `ur_chg_fwd36` (lookahead, reported separately) |

Models in every arm: Probit, flexible Probit, RF, XGB.

**Hyperparameters.** The `base` arm reuses the paper's frozen tuned settings, so it must reproduce the
paper's AUCs exactly; that is the built-in correctness check. The `ur` and `ur_fwd` arms are retuned,
because the feature set changed, by 5-fold CV on training data only with the 1-SE rule, over the same
grids used elsewhere in `ext/`: RF `min_samples_leaf` in {50, 100, 200}; XGB depth 2 with
`n_estimators` in {200, 400, 800} and learning rate in {0.03, 0.1}; flexible Probit spline df in
{3, 4, 5, 6}. Test data is never used for tuning.

**Inference.** 1,000 paired bootstrap draws, seed 42, via `ext_common.boot_indices`, same RNG
consumption order as the frozen `07_tuned.py`. Each draw scores every model and arm on the same
resampled loans, so arm-to-arm differences are paired.

**SHAP.** Same protocol as the paper: mean |SHAP| on 5,000 test loans per regime, seed 42, summed
within each original field, converted to a share of the total. The three UR features are summed into
one new group, `local_conditions`. Reported next to the paper's own shares.

## Decision rules, fixed now

**D1, predictive value.** Local unemployment adds predictive value in a regime if the AUC gain from
`base` to `ur` is **at least +0.002** and its paired bootstrap CI excludes zero. Below either
threshold: record "no predictive value" and say so plainly.

**D2, absorption.** Local unemployment absorbs the region effect if **both** hold in the high regime:
the `division` SHAP share falls by **at least 2.0 percentage points** from `base` to `ur`, **and** the
high-minus-low `division` gap shrinks by **at least 25%** of its base value (so RF's +6.3 pp would
have to fall to +4.7 or below).

**D3, orthogonality.** If `division`'s share moves by **less than 1.0 pp** while `local_conditions`
takes a share above zero, conclude that region and local unemployment carry **different**
information, and that the paper's conjecture is not supported.

**D4.** D1 and D2 are independent. A finding of "no predictive value but real absorption" is possible
and would be reported as such, because absorption is about what the model leans on, not about
accuracy.

Every arm is reported whatever it shows, including outcomes that leave the paper's conjecture
unsupported or that weaken the RQ3 region finding.

## Checks built in before any result is read

1. The `base` arm must return Probit 0.767 / 0.776 and RF 0.786 / 0.786, asserted in code against
   the frozen values. If it does not, the merge broke something and nothing else is reportable.
2. The merge must not change the row count, asserted.
3. Post-merge missing UR cells must be exactly zero, and the imputed count must equal the territory
   loan count in that split, asserted.
4. Every AUC double-computed via `ext_common.auc_checked` (`roc_auc_score` against a rank
   implementation).
5. `ur_chg_fwd36` must be absent from the `base` and `ur` feature matrices, asserted by name.

## What phase 5d will not do

- It will not claim causation. UR entering a model says the model leans on it, nothing more.
- It will not re-open the paper's region finding on its own. The paper's `division` result is
  bit-identical across machines (phase 0); phase 5d only asks what it is made of.
- It will not use the lookahead feature in any headline number.
- It will not train or test by region. That was the other half of the paper's future-research item and
  is out of scope here; if phase 5d finds absorption, that is the natural follow-up and will be named
  as such rather than quietly attempted.

## Deviation note 1, 2026-11-25: a hole in the FRED data, found before any model ran

The FRED download has **no data at all for 2025-10**, for any of the 51 states. That month lies
outside every approval window, so none of the three primary features touches it. It is reached only
by `ur_chg_fwd36` for loans approved in 2022-10, which is inside the high-rate window.

Fix, decided before any result was seen: linearly interpolate that single month from 2025-09 and
2025-11, and assert afterwards that the panel has no holes left. This affects **the lookahead arm
only**, which was already pre-registered as secondary and as never quotable as a predictive gain.
The alternative, dropping 2022-10 approvals, would have changed the sample and broken the
reproduction check in rule 1 of this addendum, which is a worse trade.

Recorded here because addendum 5 did not anticipate it and rule 2 requires deviations to be reported
rather than absorbed.

## Deviation note 2, 2026-11-25: the imputation indicator is dropped

Addendum 5 pre-registered four added columns: the three UR features plus a `ur_imputed` indicator for
the territory loans. The indicator is **not used**, because it turns out to be bit-identical to the
paper's existing `division_other` dummy: the states with no FRED series (PR, GU, VI, MP) are exactly
that Census category. Verified in the low training set, where both columns are 1 on the same 461 rows
and nowhere else. Including both makes the Probit information matrix singular, which is how it was
found.

So the UR arms add three columns, not four. Nothing is lost: the fact that a loan's unemployment rate
was imputed is still in the model, carried by a column that was already there. The script asserts the
identity at run time and logs it.

---

# Addendum 6, 2026-11-25: phase 4R, closing the retune promise and fixing the lender split

Written and committed before phase 4R runs. It exists because the `ext/` audit found two separate
problems with phase 4, one a broken promise and one a misreading.

## Part A: the secondary retune that was promised and never run

PREREG section 4 said, under Hyperparameters:

> "Primary: the paper's frozen tuned values, so the only thing changing versus the paper is the
> split. Secondary: retuned by CV on each new training set. If the two disagree, I report both."

Only the primary ran. That is a pre-registration violation, not a judgement call, and it matters
because the frozen values were cross-validated on the paper's *random* 70% of each regime, which
overlaps roughly 70% of the time split's own test rows. So phase 4's hyperparameters saw data they
are now being evaluated on.

Part A runs the secondary exactly as written: for each split (time, lender) and each regime, retune
`rf_leaf`, the XGB grid and the flexible Probit's spline df by 5-fold CV **on that split's own
training set only**, with the 1-SE rule and the same grids used elsewhere in `ext/`
(`rf_leaf` in {50, 100, 200}; XGB depth 2 with `n_estimators` in {200, 400, 800} and learning rate in
{0.03, 0.1}; spline df in {3, 4, 5, 6}). Both the frozen and retuned results are reported side by
side, whether or not they agree.

## Part B: a stratified, repeated lender split

The audit's second point is not a violation. `GroupShuffleSplit(n_splits=1, test_size=0.30,
random_state=42)` is exactly what section 4b pre-registered, so the single unstratified draw is what
I said I would do. What went wrong is the **reading**: RESULTS asserted that the 0.09 high-regime AUC
collapse was caused by lender novelty, when that split also moves the default rate from 3.09% in
training to 1.58% in test. Two mechanisms, one draw, and no way to separate them.

Part B therefore adds a design that separates them:

- `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)` within each regime, groups =
  the same `lender_id` as 4b, taking the first fold as test. This keeps lenders disjoint between
  train and test **and** balances the outcome, which `GroupShuffleSplit` does not. Test share is
  about 33% rather than 30%; that is the cost of using the stratified splitter and is accepted.
- **10 draws**, seeds 42 and 1 through 9.
- Hyperparameters: the paper's frozen values, so the split is again the only thing changing relative
  to the paper. Part A covers retuning.
- Models: Probit, flexible Probit, RF, XGB, in both regimes.
- Reported per draw: realised train and test default rates, so it is visible whether stratification
  worked; test AUC per model; and the four edges.
- Reported across draws: mean, SD, min and max of every edge, and how many of the 10 are positive.
  The across-draw spread is the uncertainty estimate for Part B. A lender-clustered bootstrap is run
  on draw 42 only, to stay comparable with phase 4's CIs without multiplying the cost by ten.

## Decision rules, fixed now

**D1, does the original finding survive?** Phase 4 found RF minus flexible Probit in the high regime
at −0.0025 under a lender split, which RESULTS reads as "no measurable advantage". That reading
stands if, across the 10 stratified draws, the mean of that edge is below +0.005 and fewer than 8 of
10 draws are positive. If 8 or more are positive and the mean exceeds +0.005, the original reading
was wrong and I say so.

**D2, how much of the collapse was the base-rate gap?** If mean high-regime AUC across the stratified
draws returns above **0.74** for every model, then a substantial part of the 0.77 to 0.67-0.70
collapse was the unstratified split rather than lender novelty, and the phase 4 write-up and every
claim built on it must be rewritten. If it stays below 0.72, lender novelty is the better
explanation and the existing caveat is sound. Between 0.72 and 0.74, both matter and I report it that
way.

**D3, was one draw enough?** Report the across-draw SD of high-regime AUC. If it exceeds 0.01, the
single-draw magnitude quoted in phase 4 was not a safe number to publish and the text says so.

**D4, Part A.** If the retuned picks differ from the frozen ones, report both sets of edges. If any
retuned edge differs from its frozen counterpart by more than 0.005, the frozen-hyperparameter
results carry a caveat naming the size of the gap.

All four are reported whatever they show, including outcomes that undo the extension's most
emphasised negative result.

## Checks built in

1. Lender disjointness asserted on every draw: no `lender_id` on both sides.
2. Stratification checked, not assumed: the realised train and test default rates are logged for
   every draw and regime.
3. Frozen-parameter arm on the paper's own random split must still reproduce the frozen AUCs, as in
   phase 5d.
4. Every AUC double-computed through `ec.auc_checked`.

## What phase 4R will not do

- It will not replace phase 4. The pre-registered `GroupShuffleSplit` result stays reported as the
  primary, because that is what was pre-specified; phase 4R sits beside it.
- It will not retune inside Part B. Mixing a new splitter and new hyperparameters in one arm would
  make the comparison uninterpretable.
- It will not touch the time split's single boundary-day overlap (`train_to` equals `test_from`),
  which the audit flagged as a nitpick. It affects one day of approvals, split by row order.

## Deviation note 3, 2026-11-25: addendum 6 Part B uses folds as well as seeds

Amended before phase 4R ran, on a setup check rather than on any result.

Addendum 6 specified "10 draws, seeds 42 and 1 through 9", each taking the first fold of
`StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)`. Checking the draws before
launching showed that scheme is nearly degenerate: the 10 test sets have a mean pairwise Jaccard
overlap of **0.674**, where two genuinely independent one-third samples would give about 0.20. The
splitter assigns lenders greedily to balance the outcome, and with a few large lenders dominating,
`shuffle` barely moves the partition. The across-draw SD from such draws would understate the real
variability, which would have made decision rule D3, "was one draw enough?", answer the wrong
question in a reassuring direction.

Replacement, fixed now: **12 draws, as all three folds of each of four seeds (42, 1, 2, 3)**. The
three folds within a seed are disjoint test sets by construction, which restores the spread: mean
pairwise Jaccard **0.209**, min 0.000, against the 0.20 reference. Stratification is unaffected and
excellent (worst train-minus-test default rate gap across all 12 draws: 0.005 pp, against 1.52 pp for
the `GroupShuffleSplit` used in phase 4). Lender disjointness is asserted on every draw as before.

Decision rules D1 to D4 are unchanged except that "10 draws" becomes "12 draws" and D1's threshold
scales with it: the original reading survives if the mean edge is below +0.005 and fewer than 10 of
12 draws are positive (the same 8-of-10 proportion, rounded up).
