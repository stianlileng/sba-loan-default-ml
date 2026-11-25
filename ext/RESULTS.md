# Extension results

Every number here comes from `ext/output/` and the logs in `logs/ext_*.log`. The design was fixed in
`ext/PREREG.md` before any of it ran. Results that make the paper look worse are in here on the same
footing as the ones that help.

Environment: Python 3.14.5 (x86_64 build) on Windows 11 ARM64, Snapdragon, 10 cores. pandas 3.0.6,
numpy 2.5.3, scikit-learn 1.9.1, statsmodels 0.15.0, xgboost 3.4.1, scipy 1.18.1, shap 0.54.1.
Seed 42 unless stated.

---

## Phase 0: the baseline reproduces

`python run_all.py` was rerun end to end. Every frozen number in CLAUDE.md came back.

| quantity | CLAUDE.md | rerun | verdict |
|---|---|---|---|
| model sample | 445,952 | 445,952 | exact |
| high test | 18,973 / 484 | 18,973 / 484 | exact |
| low test | 114,813 / 1,911 | 114,813 / 1,911 | exact |
| high train | 44,270 | 44,270 / 1,129 def | exact |
| Probit AUC high / low | 0.767 / 0.776 | 0.767 / 0.776 | exact |
| RF AUC high / low | 0.786 / 0.786 | 0.786 / 0.786 | exact |
| XGB AUC high / low | 0.784 / 0.786 | 0.784 / 0.786 | exact |
| RF−Probit high | +0.020 [0.011, 0.029] | +0.020 [+0.011, +0.029] | exact |
| RF−Probit low | +0.010 [0.005, 0.016] | +0.010 [+0.005, +0.016] | exact |
| RF−Probit high−low | +0.009 [−0.0004, 0.021] | +0.009 [−0.000, +0.021] | exact |
| tuned params | RF 50/200, XGB d2 200 lr .1/.03 | identical | exact |
| robustness RF high−low | +0.012 [0.001, 0.024] | +0.0122 [+0.0006, +0.0239] | exact |
| OOT drop Probit / RF | −0.037 / −0.049 | −0.037 / −0.049 | exact |

**Every difference in the entire pipeline is confined to XGBoost.** Probit and Random Forest outputs
are bit-identical; the Probit AMEs differ only at 1e-14.

| XGB-dependent output | difference |
|---|---|
| `tune_xgb.csv` CV grid | 44 of 48 cells differ, max 0.0037 |
| tuned test AUC | lands on 0.784 / 0.786, the published values |
| grouped SHAP shares | up to 1.7 pp, ranks up to 2 places |
| `dollars_by_model.csv` XGB rows | defaults caught up to 0.68 pp |
| OOT drop | −0.041 here vs −0.043 archived |

Three things worth knowing:

1. **XGB reproducing the headline is partly luck of the 1-SE margin.** The CV grid does not
   reproduce, but the 1-SE rule has enough slack to still select depth 2 / 200 trees / lr 0.1-high,
   0.03-low. Do not describe XGBoost as deterministic because the final AUC matched.
2. **The repo's archived log disagrees with the paper.** `logs/steps_05_to_16.log` records tuned XGB
   0.785 / 0.785 with edges +0.018 / +0.009, where the paper quotes 0.784 / 0.786. That log is from
   a different machine than the published figures.
3. **The region shift in SHAP is solid.** RF `division` share is 8.8% high against 2.5% low and is
   bit-identical across machines. Only mid-table XGB ranks move (`collateral`, `jobs`).

---

## Phase 1: a flexible benchmark takes a real bite out of the edge

The paper's Probit is linear in the index. These are the same train and test rows, the same paired
bootstrap (B = 1,000, seed 42, the paper's own draw order), with the Probit allowed to bend.

Spline df and the L2 penalty were chosen by 5-fold CV on training data only: df 6 high / 3 low
(1-SE rule would say 3 / 3), C 0.316 high / 0.0316 low. The best linear index by train CV is the
flexible Probit in the high regime and the L2 logit in the low regime.

Validation of the machinery: my bootstrap returns RF−Probit high **+0.0195 [+0.0109, +0.0287]**
against the published +0.020 [0.011, 0.029], and my recomputed base Probit matches the paper's AUC to
six decimals.

### Test AUC

| model | high | low |
|---|---|---|
| Probit (paper's) | 0.7669 | 0.7758 |
| Flexible Probit | 0.7741 | 0.7813 |
| Flexible Logit | 0.7740 | 0.7819 |
| L2 Logit | 0.7737 | 0.7816 |
| Random Forest | 0.7864 | 0.7858 |
| XGBoost | 0.7842 | 0.7857 |

### Edges, ML minus benchmark

| contrast | high | low | high − low |
|---|---|---|---|
| RF − Probit | +0.0195 [+0.0109, +0.0287] | +0.0101 [+0.0046, +0.0155] | +0.0095 [−0.0004, +0.0207] |
| RF − Flex Probit | +0.0124 [+0.0045, +0.0208] | +0.0045 [−0.0005, +0.0093] | +0.0078 [−0.0014, +0.0180] |
| RF − L2 Logit | +0.0127 [+0.0049, +0.0210] | +0.0042 [−0.0004, +0.0085] | +0.0084 [−0.0008, +0.0182] |
| XGB − Probit | +0.0173 [+0.0095, +0.0255] | +0.0099 [+0.0048, +0.0150] | +0.0074 [−0.0016, +0.0175] |
| XGB − Flex Probit | +0.0101 [+0.0045, +0.0162] | +0.0044 [−0.0001, +0.0083] | +0.0058 [−0.0013, +0.0133] |
| XGB − L2 Logit | +0.0105 [+0.0051, +0.0162] | +0.0041 [−0.0000, +0.0080] | +0.0064 [−0.0006, +0.0139] |

### Reading it

**A good chunk of the paper's ML edge was Probit rigidity, not machine learning.** Letting the Probit
bend closes **36% of the high-regime gap** (0.0195 to 0.0124) and **55% of the low-regime gap**
(0.0101 to 0.0045). That is too big to leave out of the paper.

**The high-regime claim survives.** RF still beats the best linear index by +0.0124 with a CI
excluding zero. The pre-registered primary outcome passes.

**The low-regime claim does not survive.** The paper reports RF−Probit low +0.010 [0.005, 0.016],
comfortably positive. Against a flexible benchmark it is +0.0045 [−0.0005, +0.0093] and the CI
includes zero. Same for XGB. In the low-rate regime, machine learning does not reliably beat what a
flexible linear index already achieves.

All three flexible benchmarks land within 0.0005 AUC of each other, so none of this depends on which
one is used.

### A caveat recorded rather than hidden

The unpenalised flexible fits converge but are ill-conditioned: max |coefficient| 169 (Probit) and
379 (Logit) in the high regime, against 4.6 for the base Probit. The cause is structural, not a bug.
`B_rate x variable_rate` equals `B_rate` on the 85% of loans that are variable-rate, so that block is
nearly a copy of the main effect.

Two span-preserving fixes were applied (centring `log_loan_amt` before the product, z-scoring the
generated columns), which left every AUC bit-identical and cut max |coef| from 192 to 169. The
pre-registered pivoted-QR aliasing drop then found **no exact rank deficiency**, so the columns are
near-collinear rather than aliased, and dropping them would change the model rather than just its
conditioning.

Per the PREREG failure rule, the **L2 logit is therefore the reportable flexible benchmark**: it
cannot blow up, and it agrees with the unpenalised fits to 0.0005 AUC. No conclusion changes.

---

## Phase 1F: the fair matched design, and it helps the paper

Stian's instruction was to remove any worry that one side had more data. Four asymmetries in the
paper's high-versus-low comparison were removed at once:

| asymmetry | paper | fair design |
|---|---|---|
| train defaults | 1,129 high vs 737 low | equal |
| train base rate | 2.55% vs 1.66% | equal |
| feature set | 47 cols high vs 49 low (`fix_high`) | one common 47-col spec |
| test precision | 18,973 / 484 vs 114,813 / 1,911 | matched test option |

Two anchor points, so the answer cannot be an artifact of which side was resized, 10 replicate draws
rather than one, and **every hyperparameter retuned per design and regime** so nothing is imported
from an unmatched sample.

Matched training sets are 43,000 loans per regime, not the paper's 44,270. The high training pool
holds only 43,141 non-defaults, so a 44,270-loan set with 737 defaults needs 43,533 of them and does
not exist. One loan count for both designs means F-high versus F-low isolates the event count alone.

| design | loans per regime | defaults per regime | base rate |
|---|---|---|---|
| F-high | 43,000 | 1,129 | 2.626% |
| F-low | 43,000 | 737 | 1.714% |

### Retuning changes the hyperparameters a lot

| | paper | F-high high | F-high low | F-low high | F-low low |
|---|---|---|---|---|---|
| RF `min_samples_leaf` | 50 / 200 | 10 | 10 | 10 | 25 |
| XGB | d2 200 lr .1 / .03 | d2 200 lr .1 | d2 200 lr .03 | d2 400 lr .03 | d2 200 lr .03 |
| spline df | — | 6 | 4 | 4 | 3 |

**The paper's low-regime RF was handicapped by its own tuning.** With 737 events the 1-SE rule picks
`min_samples_leaf` 200, very coarse trees. With 1,129 events it picks 10. That alone lifts low-regime
RF AUC from 0.7858 to 0.7916.

### Edges, mean over 10 replicates, matched test sets

F-high (1,129 events per regime):

| contrast | high | low | high − low |
|---|---|---|---|
| RF − Probit | +0.0223 (sd .0010, 10/10) | +0.0103 (sd .0039, 10/10) | +0.0120 (sd .0039, 10/10) |
| RF − Flex Probit | +0.0151 (sd .0010, 10/10) | +0.0044 (sd .0034, 9/10) | +0.0106 (sd .0034, 10/10) |
| XGB − Probit | +0.0171 (sd .0015, 10/10) | +0.0045 (sd .0043, 8/10) | +0.0125 (sd .0036, 10/10) |
| XGB − Flex Probit | +0.0099 (sd .0015, 10/10) | **−0.0013** (sd .0041, 5/10) | +0.0112 (sd .0033, 10/10) |

F-low (737 events per regime):

| contrast | high | low | high − low |
|---|---|---|---|
| RF − Probit | +0.0174 (sd .0026, 10/10) | +0.0125 (sd .0042, 10/10) | +0.0048 (sd .0050, 7/10) |
| RF − Flex Probit | +0.0135 (sd .0019, 10/10) | +0.0072 (sd .0033, 10/10) | +0.0064 (sd .0034, 9/10) |
| XGB − Flex Probit | +0.0110 (sd .0022, 10/10) | +0.0018 (sd .0038, 7/10) | +0.0092 (sd .0055, 9/10) |

### Paired bootstrap, replicate 0, matched test sets

| contrast | F-high high − low | F-low high − low |
|---|---|---|
| RF − Probit | +0.0109 [−0.0030, +0.0257] | +0.0064 [−0.0091, +0.0234] |
| RF − Flex Probit | +0.0112 [−0.0010, +0.0247] | +0.0085 [−0.0056, +0.0229] |
| XGB − Probit | **+0.0135 [+0.0019, +0.0258]** | +0.0063 [−0.0065, +0.0200] |
| XGB − Flex Probit | **+0.0137 [+0.0042, +0.0230]** | +0.0084 [−0.0017, +0.0188] |

### Reading it

**The default-count confound was real but it was working against the paper, not for it.** I expected
matching to shrink the regime gap. It grows it. The paper's high−low RF−Probit gap is +0.0095 with a
CI touching zero; matched at 1,129 events it is **+0.0120, positive in 10 of 10 replicates**.

**For XGBoost the regime difference becomes statistically significant under fair matching.**
XGB−Probit high−low is +0.0135 [+0.0019, +0.0258] and XGB−Flex Probit is +0.0137 [+0.0042, +0.0230],
both excluding zero. In the paper XGB's high−low is +0.007 [−0.002, +0.017], not significant. This is
the paper's RQ2 getting *stronger* once the comparison is made fair.

**But the gap depends on the event count, and that is itself a finding.** At 1,129 events per regime
high−low is +0.0120; at 737 it is +0.0048 and only 7 of 10 replicates are positive. The regime
advantage grows with how much the models have to learn from. The pre-registered rule asked for
high−low positive under both anchors and in a large majority of replicates: RF−Flex Probit passes
(10/10 and 9/10), RF−Probit passes on the mean but only 7/10 at the F-low anchor.

**The low-regime ML advantage is gone, and for XGBoost it is slightly negative.** Against a flexible
benchmark with matched events, XGB−Flex Probit in the low regime is −0.0013 with 5 of 10 replicates
positive, a coin flip. RF−Flex Probit low is +0.0044, CI [−0.0058, +0.0135]. So the honest statement
is that the ML advantage lives in the high-rate regime and does not exist in the low-rate regime once
the benchmark is flexible.

**Matching the test sets moved precision, not point estimates.** RF−Probit high−low is +0.0112 on
full test and +0.0120 on matched test, but the replicate SD goes from 0.0023 to 0.0039 because the
matched test discards 83% of low-regime test loans. So the paper's unequal test sizes were not
biasing anything; they were just making the low-regime edge look more precisely estimated than the
high-regime one.

---

*Phases 2, 3-alt, 4, 5 and 7 are still running. This file is appended to as each lands.*

---

## Phase 2: seed 42 is a lucky seed, and that matters

The whole chain rerun over 20 seeds (`[42, 1, 2, ..., 19]`). For each seed, `random_state=s`
replaces 42 everywhere: the 70/30 stratified split, the size-matched low draw, and the RF and XGB
fits. Hyperparameters held at the paper's tuned values, spline df at the phase 1 picks (6 high,
3 low). This is the **paper's design**, not the fair one; the question here is narrower: is the
published number a lucky split?

### Where seed 42 sits in the distribution of 20

Rank 1 means the lowest AUC of the 20 seeds.

| regime | model | seed 42 | rank | min | median | max |
|---|---|---|---|---|---|---|
| high | **Probit** | 0.7669 | **1 / 20** | 0.7669 | 0.7749 | 0.7859 |
| high | Flexible Probit | 0.7741 | 3 / 20 | 0.7716 | 0.7818 | 0.7931 |
| high | RF | 0.7864 | 6 / 20 | 0.7787 | 0.7893 | 0.8051 |
| high | XGB | 0.7842 | 5 / 20 | 0.7748 | 0.7895 | 0.8011 |
| low | **Probit** | 0.7758 | **2 / 20** | 0.7736 | 0.7795 | 0.7911 |
| low | Flexible Probit | 0.7813 | 4 / 20 | 0.7797 | 0.7845 | 0.7921 |
| low | RF | 0.7858 | 7 / 20 | 0.7815 | 0.7904 | 0.8002 |
| low | XGB | 0.7857 | 6 / 20 | 0.7826 | 0.7884 | 0.7978 |

**Seed 42 gives the single worst high-regime Probit of all 20 seeds, and the second worst low-regime
Probit, while RF and XGB at seed 42 sit mid-pack.** The paper's edge is inflated because the
benchmark did unusually badly on that split, not because the ML models did unusually well.

### Edges over 20 seeds

| contrast | high | low | high − low |
|---|---|---|---|
| RF − Probit | +0.0158 (sd .0042, 20/20) | +0.0087 (sd .0037, 20/20) | +0.0071 (sd .0046, **18/20**) |
| RF − Flex Probit | +0.0091 (sd .0038, 20/20) | +0.0043 (sd .0035, 18/20) | +0.0048 (sd .0051, **16/20**) |
| XGB − Probit | +0.0133 (sd .0035, 20/20) | +0.0080 (sd .0033, 20/20) | +0.0053 (sd .0039, **17/20**) |
| XGB − Flex Probit | +0.0065 (sd .0034, 18/20) | +0.0035 (sd .0031, 17/20) | +0.0031 (sd .0043, **15/20**) |

Seed 42 against the 20-seed distribution:

| quantity | seed 42 (the paper) | 20-seed mean | seed 42's percentile |
|---|---|---|---|
| RF − Probit high | +0.0195 | +0.0158 | 85th |
| XGB − Probit high | +0.0173 | +0.0133 | 90th |
| RF − Flex Probit high | +0.0124 | +0.0091 | 85th |
| XGB − Flex Probit high | +0.0101 | +0.0065 | 90th |
| RF − Probit high − low | +0.0095 | +0.0071 | 70th |
| RF − Flex Probit high − low | +0.0078 | +0.0048 | 75th |

### Reading it

**The paper's headline AUC gains are roughly 20 to 30 percent larger than the average split gives.**
RF−Probit high is +0.020 in the paper and +0.0158 on average. XGB−Probit high is +0.017 in the paper
and +0.0133 on average, a 30 percent overstatement. The direction never flips in the high regime:
20 of 20 seeds have a positive RF−Probit edge. The magnitude is what is overstated.

**The regime difference is not robust to the split.** RF−Probit high−low is positive in 18 of 20
seeds, but against a flexible benchmark it is positive in only 16 of 20 (RF) and 15 of 20 (XGB).
A quarter of the seeds give the wrong sign. The paper should not claim the regime difference is
established on a single split.

**Model ranking is stable even where magnitudes are not.** RF beats the plain Probit in every one of
the 20 seeds in both regimes. The qualitative claim "tree ensembles beat a linear-index Probit"
holds; the specific numbers move.

### A tension this creates, and how it is resolved

Phase 2 says the edge shrinks with the split (high−low +0.0071 over 20 seeds). Phase 1F says it grows
with fair matching (+0.0120 over 10 matched draws). The two are not contradictory: 1F varied only the
matched draw while sitting on the paper's single seed-42 split, so it says nothing about split
randomness, and phase 2 kept the paper's unmatched design.

Neither is the number to quote. `32_fair_seeds.py` runs the fair matched design over the same 20
split seeds so both sources of randomness move at once. That result is the headline estimate and
appears below once it lands.

---

## Phase 3a: no second high-rate episode survives the paper's own filters

Diagnostics on approvals 2004 to 2008, straight from the raw FOIA files. Two fields are simply not
reported in that era.

| field | 2004 | 2005 | 2006 | 2007 | 2008 | 2009 | 2010+ |
|---|---|---|---|---|---|---|---|
| `InitialInterestRate` % missing | 100.0 | 100.0 | 100.0 | 100.0 | 89.1 | 4.2 | 0.0 |

`FixedorVariableInterestInd` is the same story. Applying the paper's filters to 2004-2008 cuts
383,442 loans to **5,553** on the fixed/variable step alone, and every candidate 2004-06 window
leaves **zero** usable loans.

| step, approvals 2004-2008 | loans | defaults |
|---|---|---|
| approved, not cancelled or committed | 383,442 | 33,556 |
| drop unknown fixed/variable | 5,553 | 423 |
| drop missing numeric features | 5,553 | 423 |
| drop rate < 3.25 or term <= 0 | 5,535 | 419 |

**So phase 3 as pre-registered is dead and no choice of window revives it.** `rate` is the second
most important feature in every model, and neither it nor the rate type exists before 2008.

What is still possible: everything except rate is well populated for 2004-06. Business-age labels are
no worse than in the paper's own era (1.4 to 7.2% outside `AGE_MAP` for 2004-08, against 6 to 10% for
2009-2012).

| after the no-rate filters | loans | defaults | rate |
|---|---|---|---|
| ep2004 (Jul 2004 to Jun 2006) | 168,182 | 10,150 | 6.04% |
| ep2022 (the paper's high window) | 63,857 | 1,615 | 2.53% |
| low (the paper's low regime) | 385,101 | 6,379 | 1.66% |

**One more trap, caught before modelling.** Two binary features are not comparable across episodes:

| feature | ep2004 | ep2022 | paper's low |
|---|---|---|---|
| `collateral` = Y | **10.85%** | **77.61%** | 73.48% |
| `franchise` present | 5.07% | 13.57% | 8.63% |
| `revolver` = Y | 35.62% | 29.25% | 28.39% |

`collateral` at 11% against 78% is a change in reporting practice, not in the loans: the paper's own
low regime sits at 73%, right next to 2022-23. A pre-registered 25-point prevalence screen (PREREG
addendum 4) drops it from all episodes and flags `franchise` without dropping it.

### Reading it

**This belongs in the paper's limitations, stated plainly.** With `rate` in the model, the high-rate
evidence rests on one episode because the data permits only one, not because of a design choice. Any
general claim about high-rate regimes, as the paper specifies its models, is a claim about Mar 2022
to Jun 2023.

**There is a way around it, and phase 3-alt takes it.** Drop `rate` and `variable_rate` from every
model and 2004-06 becomes usable. That is a different specification, so none of it is comparable to
the paper's headline AUCs, but it does let the central claim be tested on a second hiking cycle. See
phase 3-alt at the end of this file.

---

## Phase 4: the harder splits are where the paper is most exposed

A random 70/30 split lets a model learn from loans approved next to the test loans and from the same
lenders. Two harder splits, each inside each regime, with the paper's frozen hyperparameters so the
split is the only thing changing.

### What the splits look like

| split | regime | train | test |
|---|---|---|---|
| time | high | 2022-03-01 to 2023-02-15, 44,270 loans / 1,042 def | 2023-02-15 to 2023-06-30, 18,973 / 571 |
| time | low | 2009-01-02 to 2015-05-11, 267,896 / 5,050 | 2015-05-11 to 2021-12-31, 114,813 / 1,321 |
| lender | high | 40,591 loans / 1,083 lenders / 1,256 def | 22,652 loans / 465 lenders / 357 def |
| lender | low | 249,184 / 2,156 lenders / 4,619 def | 133,525 / 924 lenders / 1,752 def |

### Test AUC

| split | model | high | low |
|---|---|---|---|
| random (the paper) | Probit / RF / XGB | 0.7669 / 0.7864 / 0.7842 | 0.7758 / 0.7858 / 0.7857 |
| time | Probit | 0.7705 | 0.7655 |
| time | Flex Probit | 0.7762 | 0.7775 |
| time | RF | 0.7866 | 0.7802 |
| time | XGB | 0.7739 | 0.7855 |
| **lender** | **Probit** | **0.6723** | 0.7554 |
| **lender** | **Flex Probit** | **0.6885** | 0.7566 |
| **lender** | **RF** | **0.6860** | 0.7550 |
| **lender** | **XGB** | **0.6971** | 0.7583 |

### Edges

Time split:

| contrast | matching | high | low | high − low |
|---|---|---|---|---|
| RF − Probit | loans | +0.0162 [+0.007, +0.025] | +0.0147 [+0.009, +0.021] | **+0.0015 [−0.010, +0.012]** |
| RF − Flex Probit | loans | +0.0105 [+0.002, +0.019] | +0.0026 [−0.003, +0.009] | +0.0078 [−0.002, +0.018] |
| XGB − Probit | loans | +0.0034 [−0.004, +0.011] | +0.0200 [+0.014, +0.026] | **−0.0166 [−0.026, −0.007]** |
| RF − Probit | events | +0.0162 | +0.0256 [+0.020, +0.032] | **−0.0094 [−0.020, −0.0001]** |
| XGB − Flex Probit | events | **−0.0023** [−0.010, +0.005] | +0.0128 | **−0.0151 [−0.024, −0.007]** |

Lender split, lender-clustered bootstrap:

| contrast | matching | high | low | high − low |
|---|---|---|---|---|
| RF − Probit | loans | +0.0137 [−0.001, +0.041] | −0.0004 [−0.012, +0.007] | +0.0141 [−0.004, +0.041] |
| **RF − Flex Probit** | loans | **−0.0025 [−0.020, +0.019]** | −0.0017 [−0.018, +0.006] | −0.0008 [−0.022, +0.024] |
| XGB − Probit | loans | +0.0248 [+0.005, +0.052] | +0.0030 [−0.004, +0.012] | +0.0219 [+0.0005, +0.049] |
| XGB − Flex Probit | loans | +0.0086 [−0.008, +0.026] | +0.0017 [−0.007, +0.009] | +0.0069 [−0.011, +0.027] |

### Reading it

**Holding out whole lenders collapses high-regime performance from about 0.77 to 0.67 to 0.70.** That
is a drop of roughly 0.09 AUC, far too large to be explained by the slightly smaller training set.
Lender identity is not a feature, so the mechanism is that lender correlates with the observables the
models do use (processing method, loan size, state, industry) and with unobserved default propensity.
Under a random split the model can exploit what this lender's loans look like, and that is worthless
on lenders it has never seen. The low regime is far less affected (0.776 to about 0.755), which makes
sense: it pools many more lenders over many more years.

**Under a lender split Random Forest loses its advantage entirely.** RF minus Flex Probit in the high
regime is **−0.0025 [−0.020, +0.019]**, and RF minus Probit in the low regime is −0.0004. Only
XGBoost keeps an edge (+0.0248 over the plain Probit, +0.0086 over the flexible one, the latter not
significant). Since the paper's headline model is Random Forest, this is the single most serious
robustness problem found.

**Under a time split the regime ordering does not survive, and for XGBoost it reverses
significantly.** RF minus Probit high−low falls to +0.0015 and its CI straddles zero. XGB minus
Probit high−low is **−0.0166 [−0.0259, −0.0074]**, significantly the wrong way. With events matched,
even RF minus Probit high−low goes significantly negative, −0.0094 [−0.0198, −0.0001]. XGB does not
beat the flexible Probit in the high regime at all under a time split (−0.0023).

**Caveat on power.** The lender-clustered CIs are wide (the high-regime test has 465 lenders and 357
defaults), so no edge there means not demonstrable, not demonstrably zero. The time-split results do
not have that excuse: those CIs are tight and some exclude zero on the wrong side.

**What this means for the paper.** The random-split edges are the most favourable of the three split
designs. Any claim that the ML advantage would survive deployment on new lenders, or forward in time,
is not supported by what is here. This needs to be a prominent caveat, not a footnote.

---

## Phase 5: beyond AUC, and here the paper gains something

Every model in each regime, with calibration fit on training data only through 5-fold out-of-fold
predictions. The Platt AUC-invariance check passed, which validates the calibration code.

### Raw RF and XGB are unusable as probabilities

| | mean predicted | actual | Brier | log loss |
|---|---|---|---|---|
| RF high, raw | **36.7%** | 2.55% | 0.1732 | 0.5153 |
| XGB high, raw | 36.3% | 2.55% | 0.1824 | 0.5315 |
| Probit high | 2.55% | 2.55% | 0.0242 | 0.1073 |

This is the class weighting doing exactly what it is designed to do, and it is why the paper is right
to use AUC. It is not a finding, but it does mean RF and XGB cannot be used for pricing or expected
loss without calibration.

### After Platt calibration

| metric, high regime | Probit | Flex Probit | RF | XGB |
|---|---|---|---|---|
| Brier | 0.02417 | 0.02411 | **0.02395** | 0.02404 |
| log loss | 0.1071 | 0.1063 | **0.1047** | 0.1052 |
| PR-AUC | 0.0799 | 0.0846 | **0.1013** | 0.0875 |
| AUC | 0.7669 | 0.7741 | 0.7864 | 0.7842 |

| metric, low regime | Probit | Flex Probit | RF | XGB |
|---|---|---|---|---|
| Brier | 0.01586 | 0.01584 | **0.01580** | 0.01580 |
| log loss | 0.0752 | 0.0748 | **0.0744** | 0.0744 |
| PR-AUC | 0.0732 | 0.0745 | **0.0814** | 0.0782 |

### Reading it

**Calibration fixes the problem completely, and after it the ML models are better on every metric.**
Platt-scaled RF goes from a Brier of 0.173 to 0.0240, best of all models, and its mean prediction
lands on 2.54% against an actual 2.55%.

**PR-AUC is where the ML advantage is largest, and the paper should lead with it.** In the high
regime RF's PR-AUC is 0.1013 against the flexible Probit's 0.0846: a **20% relative improvement**,
where the AUC advantage is +0.0124 on 0.774, about 1.6% relative. For a 2.5% base rate, PR-AUC is the
more decision-relevant summary, and it makes the ML case look considerably stronger than AUC does.
This is the cheapest win available in the whole extension.

**Prefer Platt to isotonic.** Isotonic costs PR-AUC (RF high 0.0932 against Platt's 0.1013) and
slightly reduces AUC through ties, as expected. Platt leaves AUC exactly unchanged.

**On Brier and log loss the margins are tiny.** RF's calibrated Brier beats the flexible Probit by
0.00016, a 0.7% relative improvement. So the honest statement is that the ML advantage shows up in
ranking and in precision-recall, not in overall probabilistic accuracy.

---

## Phase 5c: real dollars, and the dollar story is the strongest version of RQ2

CPI deflation to June 2026 with `CPIAUCNS`. The low regime's loans are much older, so its deflator is
far bigger, which the nominal table hides.

| | nominal lent | real lent | multiplier | nominal 3yr charge-offs | real (at charge-off month) |
|---|---|---|---|---|---|
| high test | $10.009B | $11.248B | x1.124 | $64.46M | $67.69M |
| low test | $45.840B | $63.703B | **x1.390** | $133.17M | $180.59M |

### Defaults caught and loss avoided, declining the riskiest 5%

| regime | model | defaults caught % | real loss avoided per $100M | good loans declined per $100M |
|---|---|---|---|---|
| high | Probit | 19.84 | $35,550 | $349,866 |
| high | **RF** | **24.17** | **$47,746** | $351,134 |
| high | XGB | 20.66 | $39,564 | $366,986 |
| low | Probit | **29.78** | $19,599 | $214,690 |
| low | RF | 29.15 | $18,253 | $199,596 |
| low | XGB | 29.20 | $20,252 | $226,501 |

### ML minus Probit, loss avoided, $k per $100M lent, 5% decline rate

| basis | contrast | high | low | high − low |
|---|---|---|---|---|
| nominal | RF | +13.1k [−0.7, +26.3] | **−1.3k [−2.8, −0.1]** | **+14.4k [+0.6, +28.0]** |
| real (charge-off month) | RF | +12.2k [−0.8, +24.5] | **−1.3k [−2.9, −0.2]** | **+13.5k [+0.7, +26.2]** |
| nominal | XGB | +4.5k [−3.6, +18.2] | +1.0k [−1.0, +2.8] | +3.5k [−4.6, +17.7] |
| real (charge-off month) | XGB | +4.0k [−3.6, +16.8] | +0.7k [−1.2, +2.3] | +3.4k [−4.3, +16.6] |

### Reading it

**Deflation does not change any conclusion, and that is worth stating.** Every edge moves by less
than a tenth of its size (RF high +13.1k nominal against +12.2k real). The paper's dollar table is
robust to working in real terms, so the nominal version can stay with a footnote rather than being
rebuilt.

**In dollar terms the regime difference IS significant, where on AUC it is not.** RF minus Probit
high−low is +13.5k per $100M [+0.7, +26.2] in real terms, excluding zero, while the same contrast on
AUC is +0.0095 with a DeLong p of 0.073. The dollar metric weights by loss size, and the high
regime's RF advantage happens to land on larger losses. This is the strongest honest version of RQ2
available, and the paper should use it.

**But RF is significantly worse than the Probit in the low regime in dollar terms:** −1.3k per $100M
[−2.9, −0.2], and it catches fewer defaults there (29.15% against 29.78%). So the dollar result is
not "ML is better everywhere, more so when rates are high". It is "ML pays in the high-rate regime
and costs a little in the low-rate regime".

---

## Phase 7b: the leakage audit clears every field except the one already dropped

### The `term` drop is now evidenced, not asserted

| regime | AUC of `term` alone | mean term, non-default | mean term, default |
|---|---|---|---|
| high | **0.8244** | 140.8 months | 89.2 months |
| low | 0.7315 | 124.5 months | 70.7 months |

**`term` on its own scores 0.8244 in the high regime, higher than every full 47-feature model** (the
best is RF at 0.7864). A single field fixed at origination cannot legitimately out-predict the whole
model. The paper's decision to drop it was right, and this is the number to cite for it.

### No other field behaves that way

Leave-one-feature-out test AUC, high regime (full Probit 0.7669, full RF 0.7864):

| dropped | Probit | RF |
|---|---|---|
| `log_loan_amt` | −0.0130 | −0.0140 |
| `rate` | −0.0126 | −0.0155 |
| `division` | −0.0064 | −0.0047 |
| `guar_share` | −0.0061 | −0.0012 |
| `collateral` | −0.0025 | −0.0038 |
| `processing` | −0.0017 | −0.0009 |
| `industry` | −0.0002 | −0.0017 |
| `revolver` | −0.0009 | −0.0007 |
| `variable_rate` | −0.0010 | −0.0019 |
| `corporation` | −0.0007 | −0.0003 |
| `jobs` | −0.0003 | −0.0003 |
| `business_age` | −0.0004 | **+0.0007** |
| `franchise` | −0.0002 | **+0.0010** |

No single feature is worth more than 0.0155 AUC, and `business_age` and `franchise` very slightly
*help* RF when removed. Nothing in the retained feature set looks like a leaker. The field-by-field
classification over all 42 FOIA columns is in `ext/output/phase7_leak_field_audit.csv`; the only
other field flagged revisable is `SoldSecMrktInd`, which the paper already does not use.

**One pre-registered check could not be done.** The three FOIA files are disjoint by fiscal year, so
the planned cross-vintage comparison of the same loan is impossible with this data. Reported as not
done rather than quietly replaced.

---

## Phase 7c and 7g: DeLong, and a clean p-value for RQ2

A permutation test on the regime label would pool loans scored by the high-trained models with loans
scored by the low-trained models, making the pooled AUC depend on how two different models' score
scales line up. The two test sets are disjoint instead, so variances add and DeLong gives an exact z
test with no resampling. This replaces the pre-registered permutation test and is documented as a
deviation.

| contrast | high (se, p) | low (se, p) | high − low | z | **p** |
|---|---|---|---|---|---|
| RF − Probit | +0.0195 (.0045, 1.5e-05) | +0.0101 (.0027, 2.3e-04) | +0.0095 [−0.0009, +0.0198] | 1.80 | **0.073** |
| RF − Flex Probit | +0.0124 (.0040, 2.2e-03) | +0.0045 (.0024, **0.059**) | +0.0078 [−0.0014, +0.0170] | 1.67 | **0.096** |
| RF − L2 Logit | +0.0127 (.0040, 1.4e-03) | +0.0042 (.0022, **0.058**) | +0.0084 [−0.0005, +0.0174] | 1.85 | **0.065** |
| XGB − Probit | +0.0173 (.0041, 2.0e-05) | +0.0099 (.0025, 8.7e-05) | +0.0074 [−0.0019, +0.0168] | 1.56 | **0.120** |
| XGB − Flex Probit | +0.0101 (.0029, 4.8e-04) | +0.0044 (.0021, 0.039) | +0.0058 [−0.0012, +0.0128] | 1.61 | **0.107** |
| XGB − L2 Logit | +0.0105 (.0028, 2.1e-04) | +0.0041 (.0019, 0.036) | +0.0064 [−0.0003, +0.0131] | 1.87 | **0.062** |

### Reading it

**The regime difference is not statistically significant on any specification: p runs from 0.062 to
0.120.** This is the cleanest answer to RQ2 on the paper's own design, and it is analytic rather than
resampled, so it cannot be blamed on bootstrap code. The paper should say the regime difference is
suggestive and not significant, with p around 0.07.

**The low-regime edge against a flexible benchmark is also not significant** (p 0.059 for the
flexible Probit, 0.058 for the L2 logit), confirming phase 1 independently.

**DeLong and the bootstrap agree closely**, for example RF − Probit high−low DeLong
[−0.0009, +0.0198] against bootstrap [−0.0004, +0.0207]. Both methods are therefore validated.

---

## Phase 7d: the paper's confidence intervals are too narrow by 1.3 to 1.8 times

Same-lender loans share underwriting, so resampling loans independently understates the standard
errors. Lender-clustered bootstrap on the paper's own split: 1,160 lenders in the high test, 2,456 in
the low, no draws discarded.

| contrast | iid CI | lender-clustered CI | width |
|---|---|---|---|
| RF − Probit high | [+0.0109, +0.0287] | [+0.0057, +0.0334] | **x1.55** |
| RF − Probit low | [+0.0046, +0.0155] | [+0.0020, +0.0212] | **x1.76** |
| RF − Probit high−low | [−0.0004, +0.0207] | [−0.0098, +0.0256] | **x1.67** |
| RF − Flex Probit high | [+0.0045, +0.0208] | [+0.0020, +0.0229] | x1.28 |
| RF − Flex Probit low | [−0.0005, +0.0093] | [−0.0026, +0.0128] | x1.58 |
| XGB − Probit high | [+0.0095, +0.0255] | [+0.0078, +0.0270] | x1.20 |
| XGB − Flex Probit high | [+0.0045, +0.0162] | [+0.0040, +0.0162] | x1.05 |

### Reading it

**Every interval in the paper is too narrow, by between 5 and 76 percent.** The headline high-regime
results survive anyway: RF − Probit high is still [+0.0057, +0.0334] and RF − Flex Probit high is
still [+0.0020, +0.0229], both excluding zero. So the main claim holds under proper clustering.

**The intervals that were already marginal get worse.** RF − Probit high−low goes from
[−0.0004, +0.0207] to [−0.0098, +0.0256], and RF − Flex Probit low to [−0.0026, +0.0128]. Combined
with the DeLong p-values, the regime difference should not be described as established.

**Recommendation.** Replace the published CIs with the clustered ones. It costs the paper nothing on
its main claim and removes an obvious referee objection.

---

## Phase 7e: the low regime is not one thing

Per-year test AUC inside the low regime, using the frozen low-trained models.

| year | loans | defaults | Probit | RF | XGB | RF − Probit |
|---|---|---|---|---|---|---|
| 2009 | 11,202 | 468 | 0.8081 | 0.8150 | 0.8118 | +0.0069 |
| 2010 | 13,615 | 265 | 0.7987 | 0.7980 | 0.7965 | −0.0007 |
| 2011 | 11,481 | 169 | 0.7409 | 0.7463 | 0.7467 | +0.0054 |
| 2012 | 11,852 | 145 | 0.7394 | 0.7093 | 0.7203 | **−0.0301** |
| 2013 | 12,038 | 151 | 0.7431 | 0.7537 | 0.7564 | +0.0106 |
| 2014 | 14,514 | 220 | 0.7101 | 0.7286 | 0.7227 | +0.0185 |
| 2015 | 16,665 | 284 | 0.7086 | 0.7483 | 0.7469 | **+0.0397** |
| 2020 | 10,161 | 81 | 0.7804 | 0.8148 | 0.8158 | +0.0344 |
| 2021 | 13,285 | 128 | 0.8033 | 0.7985 | 0.8103 | −0.0047 |

### Reading it

**The within-low edge swings from −0.0301 (2012) to +0.0397 (2015), a range of 0.07 AUC.** The
aggregate low-regime edge of +0.010 is an average over wildly heterogeneous years, so the regime
contrast is sensitive to which years are in the low regime. That is why the paper's 2010-15
robustness spec produces a significant high−low difference where the main spec does not: it is not an
independent confirmation, it is a different average.

**The CARES-era contamination hypothesis is not supported as stated.** I expected 2020-21 to be the
outlier. It is not: 2020 has a large positive edge (+0.0344) but 2021 is slightly negative (−0.0047),
and the single largest edge is 2015 (+0.0397). What is true is that pandemic-era loans are unusually
*predictable* in absolute terms (AUC 0.78 to 0.81, against 0.71 to 0.74 for 2012-2015).

**Recommendation.** Report the per-year table. It is more honest than presenting the 2010-15 spec as
a robustness check, and it makes the heterogeneity itself a finding.

---

## Phase 7f: the result depends on the 36-month default window

12 months leaves only 12 high-regime test defaults, so it is not estimable and was skipped. 48 months
is unavailable: only **24.9%** of high-regime loans have a full 48-month window as of 2026-06-30.
`LoanStatus` has only PIF, EXEMPT and CHGOFF, so the liquidation-inclusive variant cannot be built.

| window | contrast | high | low | high − low |
|---|---|---|---|---|
| 24 mo | RF − Probit | +0.0109 [−0.0040, +0.0253] | **+0.0182 [+0.0091, +0.0269]** | −0.0073 [−0.0245, +0.0083] |
| 24 mo | RF − Flex Probit | +0.0053 [−0.0090, +0.0184] | +0.0094 [+0.0012, +0.0170] | −0.0041 [−0.0205, +0.0121] |
| 24 mo | XGB − Probit | +0.0047 [−0.0090, +0.0166] | +0.0159 [+0.0071, +0.0242] | −0.0112 [−0.0276, +0.0046] |
| 24 mo | XGB − Flex Probit | **−0.0009** [−0.0139, +0.0115] | +0.0072 [+0.0004, +0.0134] | −0.0081 [−0.0225, +0.0051] |
| 36 mo | RF − Probit | +0.0195 [+0.0109, +0.0287] | +0.0101 [+0.0046, +0.0155] | +0.0095 [−0.0004, +0.0207] |
| 36 mo | RF − Flex Probit | +0.0124 [+0.0045, +0.0208] | +0.0045 [−0.0005, +0.0093] | +0.0078 [−0.0014, +0.0180] |

### Reading it

**At a 24-month window the regime ordering flips and the high-regime edge stops being significant.**
RF − Probit high falls to +0.0109 with a CI including zero, while the low-regime edge nearly doubles
to +0.0182 and is significant. XGB does not beat the flexible Probit in the high regime at all
(−0.0009). None of the 24-month high−low differences is significant, but all four point the other
way.

**So the paper's regime finding is specific to the 36-month definition.** This has to be disclosed.

On the mechanism, part of it is just power. By 24 months the high-regime test set has 170 defaults
against 484 at 36 months, so the high-regime edge is estimated from a third of the events and its CI
widens accordingly. But that is not the whole story: the low regime is at the same stage of its
default curve (728 of 1,911 test defaults, 38.1%, against 35.1% for high) and yet its edge *grows*
rather than widening into insignificance. So the loans that default early in the high-rate cohort
are genuinely easier for the Probit to rank than the ones that default later, and whatever the ML
models are picking up in the high regime shows up mostly in the later defaults.

| | 12 mo | 24 mo | 36 mo | 24 as % of 36 |
|---|---|---|---|---|
| high test defaults | 12 | 170 | 484 | 35.1% |
| low test defaults | 54 | 728 | 1,911 | 38.1% |

---

## Phase 1F x 2: the headline estimate, with matching and the split both varying

Phase 2 varied the split and the edge shrank. Phase 1F matched the samples and the edge grew, but it
sat on the paper's single seed-42 split. Neither is quotable. This runs the fair matched design over
the same 20 seeds, so both sources of randomness move at once. **This is the number to use.**

### The reconciliation

RF minus Probit, high minus low:

| design | estimate | directionally positive |
|---|---|---|
| paper, seed 42, unmatched | +0.0095 [−0.0004, +0.0207] | — |
| 20 seeds, unmatched (phase 2) | +0.0071 | 18/20 |
| seed 42, matched, 10 draws (phase 1F) | +0.0120 | 10/10 |
| **20 seeds, matched at 1,129 events, full test** | **+0.0092** | **19/20** |
| **20 seeds, matched at 1,129 events, matched test** | **+0.0088** | **17/20** |
| 20 seeds, matched at 737 events, matched test | +0.0058 | 14/20 |

**The two biases very nearly cancel.** Seed-42 luck inflated the paper's number by about +0.002, and
the unmatched design deflated it by about the same. The paper's +0.0095 turns out to be close to
right, for the wrong reasons. That is worth saying out loud rather than leaving the impression that
the original number was simply correct.

### Mean AUC over 20 seeds, fair matched design at 1,129 events

| model | high | low |
|---|---|---|
| Probit | 0.7754 (sd .0058) | 0.7839 (sd .0047) |
| Flexible Probit | 0.7821 (sd .0064) | 0.7888 (sd .0042) |
| RF | **0.7941** (sd .0071) | 0.7933 (sd .0045) |
| XGB | 0.7882 (sd .0070) | 0.7898 (sd .0036) |

Note that once the low regime is given the same number of defaults, **every linear model does better
in the low regime than the high one**, and RF is the only model where high edges ahead. The paper's
framing of the high regime as the harder problem is an artifact of the unmatched design.

### Edges, 20 seeds, matched at 1,129 events, matched test sets

| contrast | high | low | high − low |
|---|---|---|---|
| RF − Probit | **+0.0187** (sd .0046, **20/20**) | +0.0099 (sd .0067, 19/20) | +0.0088 (sd .0071, 17/20) |
| RF − Flex Probit | **+0.0120** (sd .0044, **20/20**) | +0.0045 (sd .0052, 16/20) | +0.0075 (sd .0065, 16/20) |
| XGB − Probit | +0.0128 (sd .0035, **20/20**) | +0.0065 (sd .0057, 16/20) | +0.0064 (sd .0058, 18/20) |
| XGB − Flex Probit | +0.0061 (sd .0031, **20/20**) | **+0.0011** (sd .0038, **10/20**) | +0.0050 (sd .0050, 15/20) |

### Reading it

**RQ1 in the high regime is the solid result of this whole project.** RF beats the flexible Probit by
**+0.0120 on average with all 20 of 20 seeds positive**, and beats the plain Probit by +0.0187,
again 20/20. XGB is smaller but equally consistent (+0.0061, 20/20). This holds with the samples
matched on loans, defaults, base rate and features, with hyperparameters retuned on the matched
samples, and across 20 independent splits. Nothing found in these extensions threatens it except the
lender split (phase 4).

**RQ1 in the low regime does not hold.** RF − Flex Probit low is +0.0045 with 16/20 positive, and
**XGB − Flex Probit low is +0.0011 with exactly 10 of 20 seeds positive**, which is a coin flip. On
the fair design, with a flexible benchmark, machine learning buys nothing in the low-rate regime.

**RQ2 is directional but not establishable.** The high−low difference is positive on average under
both anchors (+0.0088 and +0.0058) and positive in 14 to 19 of 20 seeds depending on specification,
but it is never close to unanimous and the DeLong p-value on the paper's design is 0.073. The
defensible claim is that the ML advantage is concentrated in the high-rate regime, not that the
regime difference itself is statistically established.

**The F-high versus F-low gap is itself a finding.** Matching at 1,129 events gives +0.0088 and
matching at 737 gives +0.0058, with the same loan counts. The regime gap grows with the number of
defaults available to learn from, which is a statement about when ML helps rather than about
interest rates.

---

## Phase 3-alt: a second high-rate episode, once you give up on `rate`

Phase 3a killed the pre-registered version because `InitialInterestRate` does not exist before 2008.
But everything else in the feature set does. So this drops `rate` and `variable_rate` from every
model and compares the Fed's 2004-06 hiking cycle against the paper's 2022-23 window on a rate-free
footing, with the paper's low regime as a third anchor.

**Nothing in this section is comparable to the paper's headline AUCs.** These are different models on
a smaller feature set. The only thing that transfers across is the *edge*, and even that is measured
on a design the paper does not use.

### The three groups, matched

| group | window | pool loans | pool defaults | pool rate |
|---|---|---|---|---|
| ep2004 | Jul 2004 to Jun 2006 | 168,182 | 10,150 | 6.04% |
| ep2022 | Mar 2022 to Jun 2023 (the paper's window) | 63,857 | 1,615 | 2.53% |
| low | the paper's low regime | 385,101 | 6,379 | 1.66% |

70/30 stratified split inside each group, then every training set matched to
**44,699 loans / 1,130 defaults / 2.528%**. Hyperparameters retuned per group by 5-fold CV on the
matched training data. Test sets are each group's own untouched holdout, so they keep their native
base rates (6.03%, 2.53%, 1.66%).

The pre-registered 25-point prevalence screen dropped 8 of 47 columns and left 39. It earned its
keep: `collateral` (10.8% in 2004-06 against 77.6% in 2022-23) and
`processing_Preferred Lenders Program` (17.5% against 48.8%) would both have been read as real
economics when they are reporting changes. Six SBA processing codes were constant in one episode or
the other. `franchise`, `business_age_startup`, `business_age_unanswered`, `industry_44`,
`industry_51` and `processing_other` were flagged but kept, as pre-registered.

### Within-episode test AUC

| group | Probit | Flex Probit | RF | XGB |
|---|---|---|---|---|
| ep2004 (n 50,455 / 3,045 def) | 0.6808 | 0.6873 | **0.7090** | 0.7011 |
| ep2022 (n 19,158 / 485 def) | 0.7745 | 0.7762 | 0.7837 | **0.7873** |
| low (n 115,531 / 1,914 def) | 0.7598 | 0.7632 | **0.7736** | 0.7659 |

Do not read the 0.68 against the 0.77 as "2004-06 loans are harder". The test populations are
different and the 2004-06 cohort's 36-month default window runs into 2009, so its defaults are partly
the financial crisis. Only the edges are comparable.

### Within-episode edges

| group | RF − Probit | RF − Flex Probit | XGB − Probit | XGB − Flex Probit |
|---|---|---|---|---|
| **ep2004** | **+0.0282 [+0.023, +0.033]** | **+0.0217 [+0.017, +0.026]** | +0.0203 [+0.016, +0.024] | +0.0138 [+0.010, +0.017] |
| ep2022 | +0.0093 [−0.001, +0.020] | +0.0075 [−0.003, +0.017] | +0.0128 [+0.005, +0.021] | +0.0110 [+0.004, +0.018] |
| low | +0.0139 [+0.009, +0.019] | +0.0104 [+0.006, +0.015] | +0.0061 [+0.002, +0.010] | +0.0027 [−0.001, +0.007] |

### Cross-group differences in the edge

Not pre-registered and not a paired bootstrap: the test sets are disjoint, so these are normal
approximations built from the bootstrap CI widths with variances added. Treat them as indicative.

| contrast | RF − Probit | RF − Flex Probit | XGB − Probit | XGB − Flex Probit |
|---|---|---|---|---|
| ep2004 − low | **+0.0144 [+0.007, +0.022]** | **+0.0113 [+0.005, +0.018]** | **+0.0142 [+0.008, +0.020]** | **+0.0111 [+0.006, +0.016]** |
| ep2022 − low | −0.0046 [−0.016, +0.007] | −0.0029 [−0.014, +0.008] | +0.0067 [−0.003, +0.016] | +0.0084 [+0.000, +0.017] |
| ep2004 − ep2022 | **+0.0190 [+0.007, +0.031]** | **+0.0142 [+0.003, +0.025]** | +0.0076 [−0.002, +0.017] | +0.0028 [−0.005, +0.011] |

### Pooled, both high-rate episodes together

Test 69,613 / 3,530 defaults. Probit 0.7029, Flex Probit 0.7061, RF 0.7264, XGB 0.7207.
RF − Flex Probit **+0.0203 [+0.016, +0.024]**, XGB − Flex Probit +0.0146 [+0.011, +0.018]. The
pooled number is mostly ep2004, which supplies 3,045 of the 3,530 test defaults.

### Cross-episode transfer

Train on one high-rate episode, test on the other. Drop is against that test set's own within-episode
AUC from the table above.

| direction | Probit | Flex Probit | RF | XGB |
|---|---|---|---|---|
| ep2004 to ep2022 | 0.7497 (−0.025) | 0.7459 (−0.030) | **0.7257 (−0.058)** | 0.7366 (−0.051) |
| ep2022 to ep2004 | 0.6302 (−0.051) | **0.6153 (−0.072)** | 0.6517 (−0.057) | 0.6499 (−0.051) |

Edges out of sample:

| direction | RF − Probit | RF − Flex Probit | XGB − Probit | XGB − Flex Probit |
|---|---|---|---|---|
| ep2004 to ep2022 | **−0.0240 [−0.035, −0.013]** | **−0.0203 [−0.030, −0.011]** | **−0.0131 [−0.024, −0.002]** | **−0.0094 [−0.018, −0.001]** |
| ep2022 to ep2004 | +0.0215 [+0.013, +0.030] | **+0.0364 [+0.029, +0.045]** | +0.0197 [+0.011, +0.028] | +0.0346 [+0.027, +0.043] |

### Sensitivity: equal window length

ep2004 cut to the same 16 months as the paper's window (Mar 2005 to Jun 2006), 115,400 loans and
7,975 defaults. RF − Probit +0.0220 [+0.015, +0.028], RF − Flex Probit **+0.0158 [+0.009, +0.022]**,
XGB − Flex Probit +0.0129 [+0.007, +0.019]. Smaller than the 24-month version but still clearly
positive and still above ep2022.

### Reading it

**RQ1 replicates in a completely separate high-rate episode, and without `rate` in the model.** This
is the strongest new support for the paper's main claim. RF beats the flexible Probit by +0.0217
[+0.017, +0.026] in 2004-06, three times the ep2022 figure and on a CI that is nowhere near zero. The
paper's central finding is not an artifact of one window, one cohort, or of `rate` carrying the
nonlinearity.

**But "high-rate regime" stops looking like one thing.** The two high-rate episodes differ from each
other by more than ep2022 differs from the low regime: RF − Flex Probit is +0.0142 [+0.003, +0.025]
between the episodes, against −0.0029 [−0.014, +0.008] for ep2022 against low. If the mechanism were
the rate environment, the two hiking cycles should look alike and both should beat the low regime.
They do not. The pattern looks more like "the edge grows with the number of defaults to learn from",
which is the same thing the 1,129-versus-737 comparison in phase 1F x 2 said.

**RQ2 gets partial and inconsistent support here.** ep2004 beats the low anchor on all four
contrasts, every CI excluding zero. ep2022 does not: it is negative for RF and positive for XGB. So
the pre-registered regime ordering holds for 2004-06 and fails for 2022-23 in this design. Two
honest caveats pull in opposite directions. Against the result: this is a single seed, and phase 2
showed a per-seed SD of about 0.004 on the high-regime RF edge, so ep2022's +0.0075 here and the
+0.0120 from the 20-seed matched headline are not distinguishable. For the result: ep2004's +0.0217
is far outside any seed noise band, and the 16-month cut confirms it at +0.0158.

**The transfer result is the serious one, and it points the same way as phase 4.** Training on
2004-06 and testing on 2022-23 makes the machine learning models *worse than the Probit*: RF − Probit
is **−0.0240 [−0.035, −0.013]**, significantly negative. RF loses 0.058 AUC crossing the episodes
while the Probit loses only 0.025. So RF's advantage is built out of episode-specific structure, and
it is the first thing to go when the population moves. That is the third independent time this has
shown up: the paper's own out-of-time drop (RF −0.049 against Probit −0.037), the lender split in
phase 4, and now cross-episode transfer. It should be a headline caveat, not a robustness footnote.

**The flexible Probit is the worst transferer of all, in one direction.** Going ep2022 to ep2004 it
scores 0.6153, below the plain Probit's 0.6302, so the splines are fitting source-episode shape that
does not exist in the target. Worth one sentence in the paper: flexibility is not free out of sample,
and that cuts against the ML models and the flexible benchmark alike.

**One sanity note.** Dropping `rate` and `collateral` costs the low regime only about 0.016 AUC
(Probit 0.7598 here against 0.7758 in the paper), and the ep2022 Probit actually comes in at 0.7745
without `rate` against 0.7669 with it. The sample and feature set both differ, so this is not a clean
comparison and I am not claiming dropping `rate` helps. The point is narrower: the no-rate design is
not a crippled one, so the ep2004 results are worth taking seriously.
