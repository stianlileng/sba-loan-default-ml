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
