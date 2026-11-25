# What the extensions mean for the paper

The paper itself is not edited by anything in `ext/`. This file says which claims hold, which need
rewording, and what to add. Every number traces to `ext/output/` and `logs/ext_*.log`.

## Important limitation of this file

**The manuscript is not in this repo.** The only machine-readable record of what the paper claims is
the FROZEN results block in `CLAUDE.md` plus the tables in `output/`. So the "current claim" column
below is the claim **as recorded in CLAUDE.md**, not a quotation from the paper.

I have not invented any quotations. To do the old-wording / new-wording pass properly I need the
manuscript (`.tex`, `.docx`, whatever it is) in the repo or a path to it. Drop it in and I will redo
this file with exact sentences marked up. Everything else below is complete and does not depend on
having it.

---

## The one-paragraph version

The paper's central result survives and can be stated more strongly than it is now: in the high-rate
regime, tree ensembles beat a linear-index Probit, and they still beat a *flexible* linear index by
about +0.012 AUC with all 20 of 20 seeds positive on a fully matched design. Three things need to
change. First, "ML beats Probit" is regime-specific: in the low-rate regime the advantage vanishes
against a flexible benchmark. Second, the regime difference (RQ2) is directional but not
statistically established (DeLong p = 0.073). Third, and most seriously, the advantage does not
survive holding out whole lenders, which is the setting closest to deployment. The paper should also
lead with PR-AUC rather than AUC, where the gain is 20% relative rather than 1.6%. One genuinely
new result cuts both ways: on a rate-free specification the central claim replicates in a second
hiking cycle (2004-06, RF over a flexible Probit +0.0217), but the two high-rate episodes differ
from each other more than 2022-23 differs from the low regime, and a model trained on one episode is
*worse* than the Probit on the other.

---

## Summary table

| # | Claim as recorded in CLAUDE.md | Verdict |
|---|---|---|
| 1 | Sample counts: 445,952 model sample; high test 18,973/484; low test 114,813/1,911; train 44,270 each | **Holds exactly** |
| 2 | Probit AUC 0.767/0.776; RF 0.786/0.786; XGB 0.784/0.786 | **Holds exactly** |
| 3 | RF−Probit high +0.020 [0.011, 0.029], low +0.010 [0.005, 0.016] | **Holds for this split; overstates the average split by 20-30%; CIs too narrow by 1.3-1.8x** |
| 4 | RF−Probit high−low +0.009 [−0.0004, 0.021] | **Point estimate is fine (+0.0088 on the fair design) but it is not significant: DeLong p = 0.073** |
| 5 | RF and XGB beat the Probit at predicting 3-year default | **Holds in the high regime. Fails in the low regime against a flexible benchmark. Fails under a lender split** |
| 6 | Robustness (low = 2010-15): RF high−low +0.012 [0.001, 0.024] | **Reproduces exactly, but it is not independent confirmation — see item 12** |
| 7 | Out-of-time drops: Probit −0.037, RF −0.049, XGB −0.041 to −0.043 | **Holds exactly** |
| 8 | `term` dropped for leakage | **Holds, and now has direct evidence: `term` alone scores AUC 0.8244** |
| 9 | XGB can differ in the 3rd decimal across machines | **Holds but understated; also the archived log contradicts the paper** |
| 10 | The edge is bigger in the high-rate regime | **Directional, not established. Reverses under a time split and a 24-month window** |
| 11 | (new) The design is comparable across regimes | **Not stated in the paper, and not true: defaults, base rates and feature sets all differ** |
| 12 | (new) The 2010-15 spec is a robustness check | **It is a different average over a very heterogeneous low regime, not a confirmation** |
| 13 | (new) The ML advantage is about the rate environment | **Not supported. The two hiking cycles differ from each other by more than 2022-23 differs from the low regime** |
| 14 | (new) The ML advantage would transfer to another high-rate period | **Fails. Trained on 2004-06 and tested on 2022-23, RF is significantly worse than the Probit: −0.0240 [−0.035, −0.013]** |

---

## 1. Must change: "ML beats Probit" is regime-specific

Give the Probit B-splines on `rate` and `log_loan_amt` plus three interactions, with flexibility
chosen by CV on training data only, and a large part of the gap disappears.

| | paper's Probit | flexible benchmark | RF | gap closed |
|---|---|---|---|---|
| high AUC | 0.7669 | 0.7741 | 0.7864 | **36%** |
| low AUC | 0.7758 | 0.7813 | 0.7858 | **55%** |

On the fair matched design over 20 seeds:

| contrast | high | low |
|---|---|---|
| RF − Flex Probit | **+0.0120 (20/20 seeds positive)** | +0.0045 (16/20) |
| XGB − Flex Probit | +0.0061 (20/20) | **+0.0011 (10/20, a coin flip)** |

DeLong on the paper's own split agrees: the low-regime edge against a flexible benchmark has p = 0.059
(flexible Probit) and p = 0.058 (L2 logit).

**Suggested replacement claim.** In the high-rate regime, tree ensembles beat a flexible linear-index
benchmark by about 0.012 AUC, consistently across seeds. About a third of the raw gap against the
paper's Probit reflects functional form rather than machine learning. In the low-rate regime the
advantage is not distinguishable from what a flexible linear index achieves.

**Why this makes the paper better.** "Your benchmark was too rigid" is the first thing a referee
tries. It is now pre-empted with a pre-registered design and three flexible benchmarks that agree
within 0.0005 AUC.

**Add:** the phase 1 AUC and edge tables, plus the CV table that chose the spline df, so it is
visible nothing was tuned on test.

---

## 2. Must change: the single most serious problem is the lender split

Holding out whole lenders, so no lender appears in both train and test, collapses high-regime
performance.

| lender split, high regime | AUC |
|---|---|
| Probit | **0.6723** |
| Flexible Probit | **0.6885** |
| RF | **0.6860** |
| XGB | **0.6971** |
| (random split, for reference) | 0.767 to 0.786 |

| lender split edges (lender-clustered bootstrap) | high | low |
|---|---|---|
| **RF − Flex Probit** | **−0.0025 [−0.020, +0.019]** | −0.0017 [−0.018, +0.006] |
| RF − Probit | +0.0137 [−0.001, +0.041] | −0.0004 [−0.012, +0.007] |
| XGB − Probit | +0.0248 [+0.005, +0.052] | +0.0030 [−0.004, +0.012] |

**Under a lender split Random Forest, the paper's headline model, has no measurable advantage.** Only
XGBoost keeps one. Lender identity is not a feature, so the mechanism is that lender correlates with
the observables the models do use (processing method, loan size, state, industry) and with unobserved
default propensity; a random split lets the model exploit what a given lender's loans look like, and
that is worthless on new lenders.

**Fair caveat:** the clustered CIs are wide (465 lenders, 357 defaults in the high test), so this is
"not demonstrable" rather than "demonstrably zero". The honest reading is that the data cannot show
the advantage surviving on unseen lenders.

**Suggested addition.** A robustness subsection reporting both harder splits, and a sentence in the
conclusion that the gains are demonstrated for ranking loans within the lender population observed
in training, and are not established for deployment at new lenders.

---

## 3. Must change: the magnitudes are seed-inflated and the CIs are too narrow

Seed 42 gives the **worst** high-regime Probit AUC of all 20 seeds (rank 1/20) and the second worst
low-regime Probit, while RF and XGB sit mid-pack. The edge is inflated by the benchmark doing badly,
not by ML doing well.

| quantity | paper | 20-seed mean | percentile of seed 42 |
|---|---|---|---|
| RF − Probit high | +0.0195 | +0.0158 | 85th |
| XGB − Probit high | +0.0173 | +0.0133 | 90th |
| RF − Flex Probit high | +0.0124 | +0.0091 | 85th |

And the published intervals are too narrow because same-lender loans share underwriting:

| contrast | iid CI (the paper's) | lender-clustered CI | width |
|---|---|---|---|
| RF − Probit high | [+0.0109, +0.0287] | [+0.0057, +0.0334] | **x1.55** |
| RF − Probit low | [+0.0046, +0.0155] | [+0.0020, +0.0212] | **x1.76** |
| RF − Probit high−low | [−0.0004, +0.0207] | [−0.0098, +0.0256] | **x1.67** |

**Suggested change.** Report the 20-seed mean and SD alongside the seed-42 number, and replace the
published CIs with the lender-clustered ones. Both main high-regime results still exclude zero under
clustering, so this costs the paper nothing and removes two obvious objections.

**What does not need softening.** RF beats the plain Probit in 20 of 20 seeds in both regimes. The
ranking of models is stable; only the magnitudes move.

---

## 4. Must change: RQ2 is directional, not established

The headline estimate, with matching and the split both varying over 20 seeds:

| design | RF − Probit high−low | positive |
|---|---|---|
| paper, seed 42, unmatched | +0.0095 [−0.0004, +0.0207] | — |
| 20 seeds, unmatched | +0.0071 | 18/20 |
| seed 42, matched, 10 draws | +0.0120 | 10/10 |
| **20 seeds, matched at 1,129 events** | **+0.0088 to +0.0092** | **17-19/20** |
| 20 seeds, matched at 737 events | +0.0058 | 14/20 |

**The two biases nearly cancel: the paper's +0.0095 is close to right for the wrong reasons.** Seed
luck inflated it by about +0.002 and the unmatched design deflated it by about the same.

DeLong, analytic, on the paper's own design, gives the cleanest answer:

| contrast | high−low | z | **p** |
|---|---|---|---|
| RF − Probit | +0.0095 [−0.0009, +0.0198] | 1.80 | **0.073** |
| RF − Flex Probit | +0.0078 [−0.0014, +0.0170] | 1.67 | **0.096** |
| XGB − Probit | +0.0074 [−0.0019, +0.0168] | 1.56 | **0.120** |

And it does not survive two robustness checks:

| check | RF − Probit high−low |
|---|---|
| time split (events matched) | **−0.0094 [−0.0198, −0.0001]** |
| 24-month default window | −0.0073 [−0.0245, +0.0083] |
| time split, XGB − Probit | **−0.0166 [−0.0259, −0.0074]** |
| no-rate design, ep2022 against the low anchor (section 11) | −0.0046 [−0.0162, +0.0070] |

**Suggested replacement claim.** The ML advantage is concentrated in the high-rate regime, with the
regime difference positive on average across designs and seeds but not statistically significant
(p ≈ 0.07), and reversing under a forward-in-time split and under a 24-month default definition. Do
not claim the regime difference is established.

**Section 11 goes further and should be read with this one.** On a rate-free specification that
admits the 2004-06 cycle, the two high-rate episodes differ from each other more than 2022-23 differs
from the low regime. So it is not just that the regime difference is imprecisely estimated; the
rate environment does not look like the right explanation for it.

**The one place RQ2 is significant is in dollars**, and the paper should use it:

| real terms, 5% decline rate | high | low | high − low |
|---|---|---|---|
| RF − Probit, loss avoided per $100M | +12.2k [−0.8, +24.5] | **−1.3k [−2.9, −0.2]** | **+13.5k [+0.7, +26.2]** |

Note the honest shape of that result: RF pays in the high regime and *costs* a little in the low
regime, where it catches fewer defaults than the Probit (29.15% against 29.78%).

---

## 5. Must add: the paper's design is not comparable across regimes

Never stated in the paper, and a referee will find it. Training sets are matched on loans (44,270
each) but not on anything else:

| | high train | low train |
|---|---|---|
| loans | 44,270 | 44,270 |
| **defaults** | **1,129** | **737** |
| **base rate** | **2.55%** | **1.66%** |
| **feature columns** | **47** (after `fix_high`) | **49** |

Test precision also differs by a factor of six (18,973/484 against 114,813/1,911).

**Two consequences worth reporting.** First, once matched, **every linear model does better in the
low regime than the high one** (Probit 0.7839 low against 0.7754 high), so framing the high regime as
the harder problem is an artifact. Second, the regime gap grows with the number of defaults available
(+0.0088 at 1,129 events, +0.0058 at 737, same loan counts), which is a statement about when ML helps
rather than about interest rates.

**Add:** the matching table and the two-anchor result as the primary RQ2 evidence, with the unmatched
comparison shown as the raw version.

---

## 6. Must add: lead with PR-AUC, not AUC

Cheapest win in the whole project. After Platt calibration fit on training folds only:

| high regime | Probit | Flex Probit | RF | XGB |
|---|---|---|---|---|
| AUC | 0.7669 | 0.7741 | 0.7864 | 0.7842 |
| **PR-AUC** | 0.0799 | 0.0846 | **0.1013** | 0.0875 |
| Brier | 0.02417 | 0.02411 | **0.02395** | 0.02404 |
| log loss | 0.1071 | 0.1063 | **0.1047** | 0.1052 |

**RF's PR-AUC advantage over the flexible Probit is 0.1013 against 0.0846, a 20% relative
improvement, where the AUC advantage is 1.6% relative.** For a 2.5% base rate PR-AUC is the more
decision-relevant summary and it makes the ML case considerably stronger.

**Also add a sentence on calibration.** Raw RF and XGB predict about 37% default against a 2.55%
actual (Brier 0.173 against the Probit's 0.024), because of the class weighting. Platt scaling fixes
it completely and leaves AUC unchanged, after which the ML models are best on every metric. Prefer
Platt to isotonic, which costs PR-AUC.

---

## 7. Must add: two limitations the data forces

**There is no second high-rate episode.** `InitialInterestRate` is 100% missing for approvals 2004 to
2007 and 89.1% missing in 2008; `FixedorVariableInterestInd` is ~98.6% missing in that era. Applying
the paper's filters to 2004-2008 cuts 383,442 loans to 5,553, and every candidate 2004-06 window
leaves zero usable loans. Since `rate` is the second most important feature in every model, the
2004-06 tightening cycle cannot be studied with this specification at all.

**Suggested sentence.** With an initial interest rate in the model, the high-rate evidence rests on a
single episode (Mar 2022 to Jun 2023), because the SBA FOIA files do not report that rate before
2008. A rate-free specification does reach the 2004-06 cycle; see section 11.

**The low regime is not one thing.** Per-year RF − Probit inside the low regime swings from −0.0301
(2012) to +0.0397 (2015), a range of 0.07 AUC. The aggregate +0.010 is an average over very
heterogeneous years.

**This reframes the 2010-15 robustness check.** It is not independent confirmation; it is a different
average over the same heterogeneous regime, which is why it produces a significant high−low difference
where the main spec does not. Report the per-year table instead and treat the heterogeneity as a
finding. Note also that the CARES-era contamination story does not hold up as stated: 2020 has a
large positive edge (+0.0344) but 2021 is slightly negative (−0.0047), and the largest edge is 2015.

---

## 8. Should tighten: reproducibility

| what | reality |
|---|---|
| Probit and RF | bit-identical across machines; AMEs differ at 1e-14 |
| XGB tuned test AUC | reproduced exactly (0.784 / 0.786) |
| XGB CV grid | 44 of 48 cells differ, max 0.0037 |
| XGB grouped SHAP shares | up to 1.7 pp, ranks up to 2 places |

**Two fixes.**

1. The XGB reproduction is partly luck of the 1-SE margin: the CV grid does not reproduce, but the
   rule still lands on depth 2 / 200 trees. Do not present XGB as stable because the final number
   matched.
2. `logs/steps_05_to_16.log` records tuned XGB **0.785 / 0.785** with edges +0.018 / +0.009, not the
   0.784 / 0.786 the paper quotes. That archived log is from a different machine than the published
   figures. Regenerate or label it so the replication package is internally consistent.

**Extend the caveat** to say XGB-based SHAP rankings are not stable across platforms to better than
about 2 pp, so claims resting on the exact ordering of mid-table SHAP shares should be hedged. The
region result is safe: RF's `division` share is 8.8% high against 2.5% low and is bit-identical.

---

## 9. Free win: the paper's own tuning handicapped its low-regime RF

The 1-SE rule picks RF `min_samples_leaf` 200 for the low regime because it is tuned on a sample with
only 737 defaults. Matched to 1,129 defaults it picks 10, and low-regime RF AUC rises from 0.7858 to
0.7916.

**Suggested sentence** for the robustness discussion: hyperparameters selected on an event-poor
sample understate what the model can do, so the low-regime Random Forest in the main tables is
conservative.

---

## 10. Strengthened: the `term` leakage drop now has evidence

| regime | AUC of `term` alone | mean term, non-default | mean term, default |
|---|---|---|---|
| high | **0.8244** | 140.8 months | 89.2 months |
| low | 0.7315 | 124.5 months | 70.7 months |

**`term` alone scores 0.8244 in the high regime, higher than every full 47-feature model.** A field
fixed at origination cannot legitimately out-predict the whole model. Cite this number.

No other field behaves that way: leave-one-feature-out costs at most 0.0155 AUC, and `business_age`
and `franchise` very slightly help RF when removed. The field-by-field audit over all 42 FOIA columns
is in `ext/output/phase7_leak_field_audit.csv`; the only other field flagged revisable is
`SoldSecMrktInd`, which the paper already does not use.

**Add:** a short appendix table of the field audit. It closes off the "why only `term`?" question.

---

## 11. Must add: the second hiking cycle, which both helps and hurts

Phase 3-alt drops `rate` and `variable_rate` from every model so that the 2004-06 cycle becomes
usable, matches all three training sets to 44,699 loans / 1,130 defaults / 2.528%, and retunes per
group. These numbers are not comparable to the paper's headline AUCs. Only the edges are.

**What helps: the central claim replicates on a second episode.**

| RF − Flex Probit, no-rate design | edge |
|---|---|
| ep2004 (Jul 2004 to Jun 2006) | **+0.0217 [+0.017, +0.026]** |
| ep2004 cut to 16 months, matching the paper's window length | +0.0158 [+0.009, +0.022] |
| ep2022 (the paper's window) | +0.0075 [−0.003, +0.017] |
| low (the paper's low regime) | +0.0104 [+0.006, +0.015] |

**Suggested sentence.** Because the FOIA files do not report an interest rate before 2008, we re-ran
the comparison on a specification that excludes rate entirely, which lets us add the 2004-06
tightening cycle. Random Forest beats a flexible Probit by +0.0217 AUC there [+0.017, +0.026], so the
advantage is not specific to the 2022-23 window or to the rate variable carrying the nonlinearity.

**What hurts, first: the rate environment is not the mechanism.** The two high-rate episodes differ
from each other by more than ep2022 differs from the low regime (RF − Flex Probit, +0.0142
[+0.003, +0.025] between episodes, against −0.0029 [−0.014, +0.008] for ep2022 against low; normal
approximations from the bootstrap CI widths, not a paired bootstrap). The ordering across all three
groups is ep2004 > low > ep2022, which is not what a rate-environment story predicts. Combined with
the 1,129-versus-737 event comparison in phase 1F x 2, the better description is that the ML edge
grows with the number of defaults available to learn from.

**This weakens the paper's framing, not its main result.** RQ1 gets stronger. RQ2 gets weaker: the
mechanism the paper attributes the gap to does not survive a second episode. The paper should stop
describing the regime as the cause and describe it as the setting.

**What hurts, second: the edge does not transfer across episodes.**

| trained on | tested on | RF − Probit | RF − Flex Probit |
|---|---|---|---|
| ep2004 | ep2022 | **−0.0240 [−0.035, −0.013]** | **−0.0203 [−0.030, −0.011]** |
| ep2022 | ep2004 | +0.0215 [+0.013, +0.030] | +0.0364 [+0.029, +0.045] |

Crossing from 2004-06 to 2022-23, RF loses 0.058 AUC against the Probit's 0.025, and ends up
significantly *worse* than the Probit. This is the third independent sign of the same thing: the
paper's own out-of-time drop (RF −0.049 against Probit −0.037), the lender split in section 2, and
now cross-episode transfer. All three say the ML advantage is built from structure specific to the
sample it was fit on.

**Suggested sentence.** The advantage is also local. A Random Forest trained on the 2004-06 cycle and
evaluated on 2022-23 performs significantly worse than a Probit trained the same way
(−0.0240 AUC, 95% CI [−0.035, −0.013]), consistent with the out-of-time and held-out-lender results.

**A small free point.** The flexible Probit is the worst transferer in the ep2022 to ep2004
direction, scoring 0.6153 against the plain Probit's 0.6302. Flexibility is not free out of sample,
and that applies to the benchmark as much as to the ML models. One sentence is enough.

**A pre-registration point worth a footnote.** A 25-point prevalence screen fixed before modelling
dropped `collateral` (10.8% of 2004-06 loans against 77.6% of 2022-23) and
`processing_Preferred Lenders Program` (17.5% against 48.8%). Both are reporting-practice changes,
and without the screen both would have been read as economics.

---

## Tables and figures to add, in priority order

1. Flexible-benchmark AUC and edge table (phase 1) — addresses the biggest threat.
2. Lender-split and time-split robustness table (phase 4) — the most serious caveat.
3. Fair-matching table and the 20-seed matched headline (phase 1F x 2) — the defensible RQ2 evidence.
4. PR-AUC and calibration table (phase 5) — makes the ML case stronger.
5. DeLong p-values and lender-clustered CIs (phase 7c, 7d, 7g) — proper inference.
6. Per-year low-regime AUC table (phase 7e) — reframes the robustness spec.
7. Field-audit appendix and the `term` demonstration (phase 7b).
8. Real-dollar table (phase 5c) — the one significant RQ2 result.
9. 20-seed spread table (phase 2) — honest magnitudes.
10. Second-episode table and cross-episode transfer (phase 3-alt) — the replication plus the
    strongest evidence against the rate-environment mechanism.

---

*All extension phases are complete and written up. Every number here traces to `ext/output/` and
`logs/ext_*.log`; `ext/RESULTS.md` has the full tables.*
