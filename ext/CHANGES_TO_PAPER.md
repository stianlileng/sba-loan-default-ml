# What the extensions mean for the paper

The paper itself is not edited by anything in `ext/`. This file says which claims hold, which need
rewording, and what to add. Every number traces to `ext/output/` and `logs/ext_*.log`.

## Which draft this is against

Everything below is against **`Lileng_Stian_Final_Report_v3.docx`**, dated 2026-11-24, in
`OneDrive/School/Fall 2026/Econ 675/`. That is the newest of the four drafts in that folder
(`CapstoneData/Lileng_Stian_Final_Report.docx` 2026-11-05, `_v2` 2026-11-06, `_v3` 2026-11-24). The
manuscript is not in this repo and nothing in `ext/` edits it.

Sections 1 to 11 are organised by issue and quote CLAUDE.md's frozen results block. **Section 12 is
the sentence-by-sentence pass**, with the paper's exact words quoted and a proposed replacement for
each. If you only read one section, read 12.

One thing worth knowing up front: the paper's own "Directions for Future Research" list already names
five of these extensions (second high-rate episode, regional conditions, real dollars, a stronger
Probit benchmark, at-approval term). Four of the five are now done. The fifth, at-approval term, still
needs SBA to publish the field.

---

## The one-paragraph version

The paper's central result survives and can be stated more strongly than it is now: in the high-rate
regime, tree ensembles beat a linear-index Probit, and they still beat a *flexible* linear index by
about +0.012 AUC with all 20 of 20 seeds positive on a fully matched design. Three things need to
change. First, "ML beats Probit" is regime-specific: in the low-rate regime the advantage vanishes
against a flexible benchmark. Second, the regime difference (RQ2) is directional but not
statistically established (DeLong p = 0.073). Third, and most seriously, the advantage does not
survive holding out whole lenders, which is the setting closest to deployment, though accuracy itself
does hold up there. The paper should also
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
| 5 | RF and XGB beat the Probit at predicting 3-year default | **Holds in the high regime on AUC. Fails in the low regime against a flexible benchmark on AUC, but holds on PR-AUC. Fails on held-out lenders** |
| 6 | Robustness (low = 2010-15): RF high−low +0.012 [0.001, 0.024] | **Reproduces exactly, but it is not independent confirmation — see item 12** |
| 7 | Out-of-time drops: Probit −0.037, RF −0.049, XGB −0.041 to −0.043 | **Holds exactly** |
| 8 | `term` dropped for leakage | **Holds, and now has direct evidence: `term` alone scores AUC 0.8244** |
| 9 | XGB can differ in the 3rd decimal across machines | **Holds but understated; also the archived log contradicts the paper** |
| 10 | The edge is bigger in the high-rate regime | **Directional, not established. Reverses under a time split and a 24-month window** |
| 11 | (new) The design is comparable across regimes | **Not stated in the paper, and not true: defaults, base rates and feature sets all differ** |
| 12 | (new) The 2010-15 spec is a robustness check | **It is a different average over a very heterogeneous low regime, not a confirmation** |
| 13 | (new) The ML advantage is about the rate environment | **Not supported. The two hiking cycles differ from each other by more than 2022-23 differs from the low regime** |
| 14 | (new) The ML advantage would transfer to another high-rate period | **Fails. Trained on 2004-06 and tested on 2022-23, RF is significantly worse than the Probit: −0.0240 [−0.035, −0.013]** |
| 15 | (new) The ML advantage survives on lenders not seen in training | **Fails for RF: +0.0018 over a flexible Probit across 12 stratified draws, 9/12 positive, CI spanning zero. But overall accuracy does hold up (0.759 to 0.764)** |
| 16 | (new) A single train/test split is enough to quote a lender-split magnitude | **No. Across-draw AUC SD is 0.034 to 0.068, several times any model difference** |

---

## 1. Must change: "ML beats Probit" is regime-specific (and metric-specific, see section 6)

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

## 2. Must change: on unseen lenders the ML edge goes, but performance does not collapse

**This section was rewritten on 2026-11-25.** An earlier version said holding out whole lenders
collapses high-regime AUC from about 0.77 to 0.67-0.70, a drop of 0.09, and called it the single most
serious problem found. That number was an artifact. `GroupShuffleSplit` keeps lenders disjoint but
does not balance the outcome, so it trained the high regime at a 3.09% default rate and tested at
1.58%. With a stratified group split over 12 draws (phase 4R), the drop is about **0.01 to 0.02**.
The ML-edge conclusion survives; the collapse does not.

| lender split, high regime | one unstratified draw (as first reported) | 12 stratified draws | random split |
|---|---|---|---|
| Probit | 0.6723 | **0.7593** (sd .041) | 0.7669 |
| Flexible Probit | 0.6885 | **0.7601** (sd .034) | 0.7741 |
| RF | 0.6860 | **0.7619** (sd .037) | 0.7864 |
| XGB | 0.6971 | **0.7642** (sd .039) | 0.7842 |

Edges over the 12 stratified draws, which is the number to use:

| contrast | high: mean (n positive) | low: mean (n positive) |
|---|---|---|
| **RF − Flex Probit** | **+0.0018 (9/12)** | **−0.0007 (4/12)** |
| RF − Probit | +0.0026 (7/12) | +0.0049 (9/12) |
| XGB − Flex Probit | +0.0041 (8/12) | +0.0016 (6/12) |
| XGB − Probit | +0.0049 (9/12) | +0.0072 (8/12) |

Lender-clustered CI on one draw, for comparability with the paper's intervals: RF − Flex Probit high
−0.0071 [−0.0171, +0.0115].

**Under a lender split Random Forest, the paper's headline model, has no measurable advantage.** Mean
+0.0018 over a flexible Probit across 12 stratified draws, positive in 9 of 12, with a clustered CI
spanning zero. In the low regime it is slightly negative (−0.0007, 4 of 12). XGBoost retains a small
edge (+0.0041 high, 8 of 12) but nothing that clears the draw-to-draw noise. Honest hyperparameter
tuning on the split's own training data makes this worse, not better: RF − Probit high falls from
+0.0137 to +0.0021 (phase 4R Part A).

**But performance itself holds up, and that correction matters.** High-regime AUC on unseen lenders
averages 0.759 to 0.764, against 0.767 to 0.786 on a random split. So the models still work on
lenders they have not seen; what they lose is the ML advantage over a linear benchmark.

**The variance is the headline number, not the mean.** The across-draw SD of high-regime AUC is
0.034 to 0.041, and the range runs 0.711 to 0.821. In the low regime it is wider: 0.673 to 0.856.
**Which lenders you hold out matters several times more than which model you use.** That is the most
actionable thing in this section for anyone deciding whether to deploy one of these models, and it
means no single lender-split number should be quoted as a magnitude.

**Suggested framing, replacing the earlier "collapse" language.** State that the advantage is
demonstrated for ranking loans within the lender population seen in training; that on held-out
lenders the models retain most of their accuracy but the ML-over-Probit advantage is not detectable;
and that lender composition induces AUC swings of 0.03 to 0.07, far larger than any model
difference.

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
| 20 seeds, matched at 716 events | +0.0058 | 14/20 |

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

**RQ2 does reach significance in dollars, in two of four model-cutoff cells**, and the paper
should report the full set rather than the best one:

| real terms, loss avoided per $100M | high | low | high − low |
|---|---|---|---|
| RF − Probit, 5% cutoff | +12.2k [−0.8, +24.5] | **−1.3k [−2.9, −0.2]** | **+13.5k [+0.7, +26.2]** |
| RF − Probit, 10% cutoff | +4.1k [−13.7, +20.6] | −1.4k [−5.2, +2.1] | +5.5k [−13.2, +23.1] |
| XGB − Probit, 5% cutoff | +4.0k [−3.6, +16.8] | +0.7k [−1.2, +2.3] | +3.4k [−4.3, +16.6] |
| XGB − Probit, 10% cutoff | **+11.6k [+0.8, +23.7]** | −1.4k [−5.1, +1.7] | **+13.1k [+2.2, +26.6]** |

Both pre-registered cutoffs, so the full 2x2. Two of the four high−low cells exclude zero (RF at 5%,
XGB at 10%) and two do not, and the two significant cells are mirror images of each other. Note also
the honest shape within them: RF pays in the high regime and *costs* a little in the low regime,
where it catches fewer defaults than the Probit (29.15% against 29.78%).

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
| XGB CV grid | all 48 `cv_auc` cells differ, max 0.0037 |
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

**Section 12.13 quantifies this against the manuscript.** The short version: the paper's
XGBoost numbers reproduce here but not from the repo's own archived `output/` files, and in the
dollar table the spread across environments is larger than the effect being reported.

---

## 9. Free win: the paper's own tuning handicapped its low-regime RF

The 1-SE rule picks RF `min_samples_leaf` 200 for the low regime because it is tuned on a sample with
only 737 defaults. Matched to 1,129 defaults it picks 10, and low-regime RF AUC rises from 0.7858 to
0.7916. That figure is not an isolated leaf-size effect (it also differs in event count, loan count and feature spec), so present it as the combined effect of a comparable low-regime sample.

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
paper's own out-of-time drop (RF −0.049 against Probit −0.037), the held-out-lender result in section 2, and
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
`processing_Preferred Lenders Program` (17.5% against 48.8%). The `collateral` case is clearly a reporting change, because the paper's own low regime sits at 73.5%, right beside 2022-23's 77.6%; the PLP case may instead be a genuine twenty-year shift in program use, and nothing in the data distinguishes the two. Either way both are too different across episodes to compare,
and without the screen both would have been read as economics.

---

## 12. The sentence-by-sentence pass

Against `Lileng_Stian_Final_Report_v3.docx` (2026-11-24). Quotes are exact. Nothing here edits the
manuscript. Ordered by where it appears in the paper.

Priority key: **[P1]** wrong or unsupported as written, fix before anyone reads it. **[P2]** holds but
understates or overstates, reword. **[P3]** free improvement, no error.

---

### 12.1 Abstract

**[P1] The "both regimes" claim needs a benchmark qualifier.**

> OLD: "In my main specification, both ML models beat Probit in both regimes, by about 0.01 AUC under
> low rates and 0.02 under high rates."

> NEW: "In my main specification, both ML models beat Probit in both regimes, by about 0.01 AUC under
> low rates and 0.02 under high rates. Against a more flexible Probit with splines on rate and loan
> size, the high-rate advantage survives at about 0.012 AUC, but the low-rate advantage does not:
> XGBoost's low-rate edge over the flexible benchmark is +0.001, positive in exactly 10 of 20 splits."

Why: phase 1 and phase 1F x 2. The plain Probit is a weak benchmark, and roughly half the low-regime
edge is nonlinearity in rate and loan size that a spline Probit also captures. A referee will ask for
this benchmark, and the paper's own future-research list promises it.

**[P2] "significant in only one of four" rests on a check that is not independent.**

> OLD: "The edge is larger under high rates in every comparison, but significant in only one of four,
> so the evidence is directional and bounded."

> NEW: "The edge is larger under high rates in most comparisons, but not significantly so: an
> analytic DeLong test gives p = 0.073, and the difference reverses under a forward-in-time split. I
> read the evidence as directional and bounded."

Why: the "one of four" that is significant is the 2010-15 robustness spec, which is a different
average over a heterogeneous low regime rather than independent confirmation (section 7 and phase
7e). DeLong on the paper's own design is the cleaner statement, and it does not require counting
comparisons.

**[P3] Add one sentence on the second episode and on transfer.**

> ADD, after the out-of-time sentence: "On a specification that excludes the interest rate, which lets
> me add the 2004-06 tightening cycle, the ML advantage replicates (+0.022 AUC over a flexible
> Probit). But a model trained on 2004-06 performs significantly worse than a Probit on 2022-23
> loans, and the Random Forest advantage also disappears when whole lenders are held out."

Why: phase 3-alt and phase 4. Both are new results and both belong in the abstract, the first because
it strengthens the paper and the second because it bounds it.

---

### 12.2 Introduction and stated results

**[P1] "I find four main results" should become five, and result one needs the qualifier.**

> OLD: "First, both ML models beat Probit in both regimes, by about 0.01 AUC under low rates and 0.02
> under high rates."

> NEW: "First, both ML models beat Probit in both regimes, by about 0.01 AUC under low rates and 0.02
> under high rates; against a flexible Probit the high-rate advantage holds at about 0.012 AUC while
> the low-rate advantage does not survive."

> ADD as a fifth result: "Fifth, the advantage is local. It disappears when whole lenders are held out
> of training, even though overall accuracy there does not, and a model trained on the 2004-06 hiking
> cycle does significantly worse than a Probit on 2022-23 loans."

---

### 12.3 Model section

**[P1] The design is not comparable across regimes, and the paper says the opposite.**

> OLD: "For the low-rate training set, I take a random draw of the same size, stratified on default,
> so both regimes train on the same amount of data. Test sets are the full regime test sets and are
> not size-matched."

> NEW: "For the low-rate training set, I take a random draw of the same size, stratified on default,
> so both regimes train on the same number of loans. Matching on loans does not match on defaults:
> because the high regime defaults at 2.53% and the low at 1.66%, the high-rate training set contains
> about 1,129 defaults against about 737 in the low-rate set. Since what a model can learn about a
> rare event depends on the number of events, not the number of rows, the two regimes are not on equal
> footing. Appendix X reports a fully matched design in which both regimes are matched on loans,
> defaults, base rate and feature set; the high-minus-low edge there is +0.009, close to the main
> estimate, because matching and seed luck happen to push in opposite directions."

Why: phase 1F and phase 1F x 2, and summary-table item 11. This is the single most likely referee
objection to the design, and the honest answer helps the paper: the matched number is +0.0088, close
to the paper's +0.009.

**[P2] The feature-set asymmetry is applied to one regime only.**

> OLD: "In the high-rate training set, two categories had no defaults, so I merge CAPLine into the
> other processing group and drop the unanswered business-age indicator."

> NEW: "In the high-rate training set, two categories had no defaults, so I merge CAPLine into the
> other processing group and drop the unanswered business-age indicator. Because this was applied only
> to the high-rate models, the two regimes did not use an identical feature set; the matched design in
> Appendix X applies the same 47 columns to both and the results are unchanged in direction."

Why: phase 1F. It is a small thing, but it is the kind of asymmetry a careful reader will find, and it
costs one clause to disclose.

**[P2] The class weights differ across regimes by construction.**

> OLD: "To handle the rare defaults, the ML models weigh each default by the ratio of non-defaults to
> defaults in its training set, about 38 under high rates and 59 under low rates."

> NEW: "...about 38 under high rates and 59 under low rates. The weights differ because the base rates
> differ; the matched design in Appendix X equalises them. Note also that this weighting makes the raw
> ML scores useless as probabilities: the Random Forest's mean predicted probability is 36.7% against
> an actual 2.55%. I therefore use AUC for ranking throughout, and report Platt-calibrated
> probabilities where a probability is needed."

Why: phase 5. The calibration result is worth having because it turns an apparent weakness into a
clean methodological point, and it is the setup for the PR-AUC addition below.

**[P3] Name the bootstrap's limitation where the bootstrap is introduced.**

> OLD: "AUC is the main metric, with 95% confidence intervals from 1,000 paired bootstrap draws, where
> each draw scores all three models on the same resampled loans."

> NEW: "...on the same resampled loans. Because loans from the same lender are correlated, this
> loan-level bootstrap understates uncertainty; a lender-clustered bootstrap gives intervals 1.3 to
> 1.8 times wider, and I report those alongside the main intervals."

Why: phase 7d.

---

### 12.4 Main AUC results

**[P3] Lead with PR-AUC. This is the cheapest improvement in the whole extension.**

> ADD after the Table 6 discussion: "AUC weights every loan pair equally, which is not what a lender
> screening a 2.5%-default portfolio cares about. On precision-recall AUC, which focuses on the
> high-risk tail, the Random Forest gap is much larger in relative terms: 0.101 against the flexible
> Probit's 0.085 in the high regime, a 20% relative improvement, where the AUC gap of +0.012 on 0.774
> is about 1.6% relative. Bootstrapping the PR-AUC gaps on the same 1,000 paired draws, Random Forest
> beats the flexible Probit by +0.0167 [+0.0011, +0.0330] in the high regime and +0.0069
> [+0.0020, +0.0130] in the low. The low-regime gap is therefore statistically significant on PR-AUC,
> where on AUC it is not. XGBoost's PR-AUC gap is significant in the low regime (+0.0037
> [+0.0010, +0.0066]) but not in the high (+0.0029 [−0.0063, +0.0135]). I report both metrics,
> because they disagree about which regime the advantage is clearest in: AUC favours the high regime,
> PR-AUC the low."

Why: phase 5 and 5e. Two reasons this matters more than it first looks. PR-AUC is the standard metric
for rare events and the paper currently reports its result on the metric least favourable to it. And
PR-AUC is the one place the low-regime claim survives a flexible benchmark, which means section 1
above ("ML beats Probit is regime-specific") should be stated as metric-specific too.

**Important interaction with section 1.** Section 1 says the low-regime advantage fails against a
flexible benchmark. That is an AUC statement. On PR-AUC the low-regime advantage holds for both RF
and XGB with CIs excluding zero. The honest combined claim: against a flexible benchmark the
low-regime advantage is undetectable on AUC and detectable on PR-AUC, and the high-regime advantage
is the reverse for XGBoost. Do not state either metric's verdict as the verdict.

---

### 12.5 The RQ2 section

**[P1] "I can't say the difference is real" is right, but the supporting argument should change.**

> OLD: "Across the main and robustness specifications, the extra edge is positive in all four
> comparisons but significant in only one (see Robustness)."

> NEW: "An analytic DeLong test on the main specification gives a high-minus-low difference of
> +0.0095 [-0.0009, +0.0198], z = 1.80, p = 0.073. Across 20 random splits of a fully matched design
> the difference averages +0.009 and is positive in 17 to 19 of 20, so it is a consistent direction
> rather than a significant effect."

Why: counting significant comparisons across specifications that share data is not inference, and one
of the four is the 2010-15 spec, which is not independent. DeLong plus the 20-seed count says the same
thing defensibly.

**[P1] The "wide intervals" explanation is incomplete and points the wrong way.**

> OLD: "The intervals are fairly wide, likely because there are only 484 defaults in the high-regime
> test set."

> NEW: "The intervals are wide because there are only 484 defaults in the high-regime test set, and
> they are also too narrow for what they claim to measure: clustering the bootstrap by lender widens
> them by a factor of 1.3 to 1.8, because loans from the same lender are not independent."

Why: phase 7d. As written the sentence invites the reader to think the only problem is sample size,
when the reported intervals are themselves optimistic. Both things are true and the paper should say
both.

**[P2] Two robustness results reverse the sign and are not currently reported.**

> ADD: "The difference does not survive two checks. Under a forward-in-time split, where models train
> on the earliest 70% of each regime and are tested on the latest 30%, the Random Forest high-minus-low
> difference falls to +0.002 and goes significantly negative with defaults matched (-0.009
> [-0.020, -0.0001]); for XGBoost it is -0.017 [-0.026, -0.007]. Under a 24-month default window the
> difference is -0.007 [-0.025, +0.008]."

Why: phase 4 and phase 7f. These hurt the paper, which is exactly why they need to be in it.

---

### 12.6 Robustness section

**[P2] The 2010-15 spec is framed as confirmation and is not.**

> OLD: "Across both specifications, the extra edge under high rates is positive in all four
> comparisons but significant in only one. So, I keep the main specification as the main result and
> read RQ2 as directional and bounded."

> NEW: "The 2010-15 specification is not independent confirmation of the main result; it is a
> different average over a very heterogeneous low regime. Year by year, the Random Forest's edge over
> Probit inside the low regime ranges from -0.030 in 2012 to +0.040 in 2015, a spread of 0.07 AUC,
> which is far larger than the regime difference under study. The 2010-15 spec produces a significant
> high-minus-low difference where the main spec does not because it drops the particular years that
> happen to dilute it, not because it corrects a bias. I read the heterogeneity itself as the finding
> and keep the main specification as the main result."

Why: phase 7e and summary-table item 12. Also worth noting: the paper's CARES explanation for this
does not hold as stated. 2020 has a large positive edge (+0.034) but 2021 is slightly negative
(-0.005), and the single largest edge is 2015, which is in both specifications.

**[P2] The explanation for the reversal has a simpler cause.**

> OLD: "This suggests the 'harder to predict under high rates' pattern came from 2009 and 2020–21
> being easier to predict, not from high rates themselves."

> NEW: "This suggests the 'harder to predict under high rates' pattern is not about high rates. A
> cleaner test points the same way: once both regimes are matched on defaults as well as loans, every
> linear model scores higher in the low regime than the high one, so the original ordering was an
> artifact of the low-rate training set having fewer defaults to learn from."

Why: phase 1F. The paper's explanation is a guess about particular years; the matched design gives a
mechanism and it is the more likely one.

---

### 12.7 Out-of-time check

**[P2] The paper's own reading is right and can be made stronger.**

> OLD: "The bigger takeaway is that which regime a model is trained on matters more than which model
> is used, which supports training separate models for each regime."

> NEW: "The bigger takeaway is that which sample a model is trained on matters far more than which
> model is used. Three independent checks say so. Out of time, Random Forest loses more than Probit
> (-0.049 against -0.037). Holding out whole lenders, the Random Forest advantage over a flexible
> Probit disappears (+0.002 on average across twelve stratified lender draws, positive in nine of
> twelve, with a cluster-robust interval spanning zero), although overall accuracy holds up at 0.759
> to 0.764. Training on the 2004-06 hiking cycle and testing on 2022-23, Random Forest is
> significantly worse than Probit (-0.024 [-0.035, -0.013]). The flexible machine learning models gain
> the most from structure specific to their training sample and lose the most when it changes."

Why: phases 3-alt and 4. The paper already has the right instinct here; the extensions give it three
pieces of evidence instead of one, and this is the most defensible framing of the whole paper.

---

### 12.8 Lender losses

**[P2] The dollar result is stronger in real terms, and that is where RQ2 is actually significant.**

> OLD: "Even at the upper ends of the confidence intervals, ML's extra savings under high rates are
> about $25,000 per $100 million, under 4% of the $640,000 in losses."

> NEW: "Even at the upper ends of the confidence intervals, ML's extra savings under high rates are
> about $25,000 per $100 million, under 4% of the $640,000 in losses. Deflating charge-offs and loan
> amounts to constant 2026 dollars leaves every figure within a tenth of its nominal value, so the
> regime comparison is not an inflation artifact. In real terms the high-minus-low difference in
> losses avoided is +$13,500 per $100 million [+$0.7k, +$26.2k] for Random Forest at the 5% cutoff
> and +$13,100 [+$2.2k, +$26.6k] for XGBoost at 10%, both excluding zero, while the other two
> model-cutoff combinations do not (+$5,500 and +$3,400). The regime difference is therefore
> detectable in dollars where it is not on AUC, but in two of four cells rather than uniformly, and
> the two that clear zero are mirror images of each other. Note the shape within them: Random Forest
> pays in the high regime and costs a little in the low regime, where it catches slightly fewer
> defaults than Probit (29.15% against 29.78%)."

Why: phase 5c. The paper's own future-research list asks for real dollars; this delivers it, and the
deflation-invariance point is clean and costs one clause.

**Correction, 2026-11-25.** An earlier version of this item called the 5% figure "the one place in
the paper where the regime difference is statistically significant" and reported only that cutoff.
`27_real_dollars.py` computes both pre-registered cutoffs; at 10% the RF contrast is +$5,500
[−$13.2k, +$23.1k], not significant, while XGBoost at 10% is significant and had also gone
unreported. Caught by the `ext/` audit. The full 2x2 is now in `RESULTS.md` phase 5c and in section 4
above.

---

### 12.9 Limitations

**[P1] "One high-rate episode" is now partly answered, and the reason is different from what the
paper implies.**

> OLD: "One high-rate episode. The high regime covers only one hiking cycle (March 2022 to June
> 2023), so I can't tell whether the results would hold in a different high-rate period with different
> economic conditions."

> NEW: "One high-rate episode in the main specification. The SBA file does not report an initial
> interest rate for approvals before 2008, so the 2004-06 hiking cycle cannot be used with this
> specification at all. On a specification that drops rate entirely, the ML advantage does replicate
> in 2004-06 and is in fact larger there. But the two hiking cycles differ from each other by more
> than 2022-23 differs from the low regime, so the rate environment does not look like the right
> explanation for the gap, and a model trained on one episode does not transfer to the other."

Why: phase 3a and phase 3-alt. This is the most important single correction in this file, because the
paper's future-research section states the opposite (see 12.10).

**[P2] Add the lender limitation, which is the most serious one found.**

> ADD: "Held-out lenders. The 70/30 split is random, so a model can learn from other loans made by the
> same lender as a test loan. Holding out whole lenders instead, using a stratified group split
> repeated over twelve draws, overall accuracy holds up: high-regime AUC averages 0.759 to 0.764
> against 0.767 to 0.786 on a random split. What does not hold up is the ML advantage. Random Forest
> beats a flexible Probit by only +0.002 on average, positive in nine of twelve draws, with a
> lender-clustered interval spanning zero. Two further points matter. Lender composition is a large
> source of variance in its own right: AUC ranges from 0.711 to 0.821 across draws in the high regime
> and 0.673 to 0.856 in the low, so which lenders are held out matters several times more than which
> model is used. And re-tuning hyperparameters on each split's own training data lowers the tree
> models further, so these figures are if anything generous to them. Since deployment means scoring
> loans from lenders not in the training data, the random-split ML advantage should be read as an
> upper bound."

Why: phase 4. This is the most serious problem the extensions found and it currently has no place in
the paper at all.

**[P2] The default-window choice is load-bearing and is presented as neutral.**

> ADD to the "Data quality" or default-definition discussion: "The 36-month window is also a
> modelling choice with consequences. At 36 months the Random Forest regime difference is +0.009
> [-0.0004, +0.021]; at 24 months it reverses to -0.007 [-0.024, +0.008], and for XGBoost to -0.011
> [-0.028, +0.005]. A 12-month window cannot be estimated at all, because only 26 high-regime
> training loans and 12 high-regime test loans default that early. The sign of the regime comparison
> therefore depends on the horizon, and I report 36 months because it is the longest window every
> vintage can support, not because it is the most favourable."

Why: phase 7f. Saying this explicitly is much better than having a referee discover it.

**Correction, 2026-11-25.** An earlier version of this item claimed a significant 12-month regime
difference of +0.013 [+0.001, +0.026]. That number does not exist. The high regime was skipped at the
12-month window for want of defaults, as `ext/output/phase7f_run.log` records and as phase 7f in
`RESULTS.md` already said; the figure was mistakenly carried over from `phase1f_bootstrap.csv`, where
+0.0135 [+0.0019, +0.0258] is the F-high XGB-minus-Probit high-minus-low edge under a different
design. Caught by the `ext/` audit. Nothing else in this file or in `RESULTS.md` used it.

**[P2] The AUC ceiling claim is contradicted by the lender split.**

> OLD: "Application data only. There is no credit history or firm financial data, which likely caps
> AUC around 0.79 for any model."

> NEW: "Application data only. There is no credit history or firm financial data. On a random split
> this appears to cap AUC around 0.79 for any model, but that ceiling is partly an artifact of the
> split: holding out whole lenders, high-regime AUC averages about 0.76 and varies from 0.71 to 0.82
> depending on which lenders are held out, so the achievable accuracy on genuinely new lenders is
> both somewhat lower and far more variable than the main results suggest."

Why: phase 4. As written, 0.79 reads as a data limit; it is a data limit under a favourable split.

**[P3] The term-leakage limitation now has direct evidence.**

> OLD: "The SBA confirmed that the term field is updated when a loan is modified or charged off
> (SBA Office of the Chief Data Officer, personal communication, October 16, 2026), so I can't use
> loan term at all."

> NEW: "...so I can't use loan term at all. As a direct demonstration, `term` on its own, with no
> other feature, scores an AUC of 0.824 on the high-rate test set, higher than any full model without
> it. A field reported at approval cannot rank 36-month outcomes that well."

Why: phase 7b. One number makes the leakage argument unanswerable, and the paper's second stated
contribution rests on it.

---

### 12.10 Directions for future research

**[P1] The second-episode item contains a claim that is now known to be false.**

> OLD: "A second high-rate episode. The Fed also raised rates from 1% to 5.25% between 2004 and 2006.
> Adding that cycle as another regime would show whether the results hold beyond 2022–23. My cleaned
> file already covers loans from 2004 on, so this wouldn't need new data."

> NEW: "A second high-rate episode, with a caveat. The Fed also raised rates from 1% to 5.25% between
> 2004 and 2006, and the cleaned file covers loans from 2004 on. But `InitialInterestRate` is 100%
> missing for approvals from 2004 to 2007 and 89.1% missing in 2008, and `FixedorVariableInterestInd`
> is missing at a similar rate, so applying this paper's filters to 2004-2008 leaves 5,553 of 383,442
> loans and no usable 2004-06 window. The cycle can only be studied on a specification that drops the
> interest rate; Appendix X does this, and the ML advantage replicates there. Studying it with rate in
> the model would require a data source the SBA file does not provide."

Why: phase 3a. The sentence "this wouldn't need new data" is wrong as stated, and it is the kind of
thing a referee or a replicator will check first. Four of the five other future-research items are now
done, so this section needs rewriting anyway.

**[P3] Mark the completed items.**

- "Real dollars" is done (phase 5c, section 12.8) and should move into the paper.
- "A stronger Probit benchmark" is done (phase 1) and should move into the paper.
- "Regional economic conditions" is now **half** done (phase 5d, section 13). The unemployment-as-a-
  feature half is answered and should move into the paper. The train-and-test-by-region half is not
  attempted, so keep that part in the future-research list.
- "Rates vs who got approved" is not attempted. Leave it.
- "At-approval loan term" still depends on SBA publishing the field. Leave it.

---

### 12.11 Conclusion

**[P1] The closing summary needs the two bounds.**

> OLD: "ML's edge is larger under high rates in all four comparisons, but only one of those
> differences is statistically significant, so the evidence is directional and bounded rather than
> conclusive."

> NEW: "ML's edge is larger under high rates in most comparisons, but the difference is not
> statistically significant (DeLong p = 0.073) and it reverses under a forward-in-time split, so the
> evidence is directional and bounded rather than conclusive. Two further bounds matter. The advantage
> is specific to the plain Probit benchmark in the low regime: against a Probit with splines on rate
> and loan size, the low-rate advantage disappears. And it is specific to the random split: holding
> out whole lenders, it disappears in both regimes, although overall accuracy there holds up."

**[P3] The strongest available closing sentence.**

> OLD: "The biggest difference in this paper is not between ML and Probit but between regimes."

> NEW: "The biggest difference in this paper is not between models but between samples. Whether a
> model is trained on the right loans, from the right period and the right lenders, matters several
> times more than whether it is a Probit or a Random Forest."

Why: this is what the out-of-time drop, the lender split and the cross-episode transfer all say, and
it is a stronger and better-supported claim than the one the paper currently closes on. It also
reframes a set of negative robustness results as the paper's main contribution, which is both honest
and more publishable.

---

### 12.12 Numbers in the paper that the rerun confirms

Checked against the baseline rerun and the paper's own tables. No action needed; listed so the next
revision does not re-litigate them.

| paper location | claim | status |
|---|---|---|
| Table 1 | sample construction to 445,952 | ties exactly |
| Table 1 note | 3,006 rate < 3.25, 197 term <= 0, 1 both | ties exactly; and the phase 3-alt no-rate pools are the 449,155 regime sample minus exactly those 197 loans (448,958), which is a clean independent check on both |
| Table 2 | high 9,884/156 and 53,974/1,460; low 79,648/910 and 305,649/5,475, totals 63,858/1,616 and 385,297/6,385 | ties exactly, every cell |
| Table 6 | all nine AUCs and all six edge CIs | ties exactly |
| Table 6 note | 133,786 test loans, 2,395 defaults | ties (18,973 + 114,813; 484 + 1,911) |
| Table 7 | OOT drops -0.037 / -0.049 / -0.041 | ties exactly |
| Table 8, RF row | +13.1 / +4.2 / -1.3 / -0.9 per $100M | ties exactly, to the stated decimal |
| Robustness | low 2010-15 test 80,165 loans / 1,234 defaults; RF high-low +0.012 [0.001, 0.024] | ties exactly |
| Tuned settings | RF leaf 50 / 200; XGB depth 2, 200 trees, lr 0.1 / 0.03 | ties exactly |
| RQ3, RF and Probit | SHAP rate share 28.6 to 18.6 (RF), 16.3 to 15.4 (Probit) | ties exactly, and bit-identical across machines |
| RQ3, region shift | +2.7 Probit, +6.3 RF, +5.2 XGB | RF and Probit tie and are bit-identical |
| Appendix A1 | every AME and both 1-SD figures (rate +0.42 pp both regimes, log loan -1.20 / -0.82, rate 0.95 / 0.57) | ties exactly |

So the entire Probit and Random Forest side of the paper reproduces exactly, including the parts that
carry the main argument.

---

### 12.13 One reproducibility problem the paper should disclose more fully

**[P2] Every XGBoost-derived number reproduces on this machine but not from the repo's own archived
outputs, and for the dollar table the spread is larger than the effect.**

The paper discloses that XGBoost can move in the third decimal of AUC. The variation reaches further
than that. Re-running `run_all.py` reproduced the paper's figures exactly, but the files sitting in
`output/` disagree with the manuscript for every XGBoost quantity, which means they came from a
different run than the one the paper was written from:

| XGB quantity | paper text | my rerun | archived `output/` |
|---|---|---|---|
| SHAP rate share, low to high | 28.0 to 18.2 | 28.0 to 18.2 | 27.9 to **17.6** |
| Table 8, XGB-Probit high 5% | +4.5k | +4.5k | **+7.3k** |
| Table 8, XGB-Probit high 10% | +12.3k | +12.3k | **+8.3k** |
| Table 8, XGB-Probit low 5% | +1.0k | +1.0k | **+1.9k** |
| Table 8, XGB-Probit low 10% | -1.2k | -1.2k | **-0.5k** |
| OOT drop | -0.041 | -0.041 | -0.043 (archived log) |

The AUC and dollar figures for Probit and Random Forest are bit-identical across all three. The
problem is confined to XGBoost, and the paper's text is on the right side of it.

Two things follow. First, the XGB dollar column swings by $650 to $4,010 per $100M across
environments, against reported effects of $1,000 to $12,300. The paper's sentence that "Random Forest
and XGBoost switch places between cutoffs" is true in both runs, but the magnitudes are not stable
enough to report to one decimal. Either report the XGB dollar figures averaged over several seeds, or
round them and say they are indicative.

> SUGGESTED ADDITION to the reproducibility or data-quality note: "XGBoost results are not
> bit-reproducible across platforms. On re-running the full pipeline, Probit and Random Forest outputs
> were identical, while XGBoost moved by up to 0.0037 AUC in the cross-validation grid, up to 1.7
> percentage points in SHAP shares, and by up to $4,000 per $100 million in the loss-avoided
> table. The reported XGBoost figures should be read as indicative at that precision; the Probit and
> Random Forest comparisons, which carry the paper's main argument, are exact."

Second, and separately: the archived `output/` directory should be regenerated from the run the paper
quotes, so the repo and the manuscript agree. Right now a replicator who opens
`output/dollars_by_model.csv` will not find Table 8. That is a five-minute fix and worth doing before
submission. It is also the reason nothing in `ext/` overwrote `output/`: the rerun was parked in
`ext/output/baseline_rerun/` instead, so both versions are preserved and comparable.

---

## 13. Free win: the paper's own conjecture about region is testable, and it holds

The paper's Hypotheses and Conjectures section says:

> "Third, if region matters more for predicting default under high rates (see the RQ3 results), that
> shift may reflect regional economic conditions, such as local unemployment, rather than anything
> about the loans themselves. Loan-level data alone can't test this."

Merging 51 FRED state unemployment series on state and approval month tests it. Three approval-time
features, on the paper's own design, pre-registered as addendum 5. The conjecture holds.

**The region shift is substantially local labour-market conditions.** Adding unemployment cuts the
high-regime `division` SHAP share by 4.0 to 4.4 points in all three models, and collapses the
high-minus-low region gap:

| high regime | `division` share, base | with unemployment | high−low region gap |
|---|---|---|---|
| Probit | 10.3% | 6.3% | +2.7 to **−1.0** |
| RF | 8.8% | 4.8% | +6.3 to **+2.7** |
| XGB | 7.4% | 3.0% | +5.2 to **+1.4** |

**And the absorption survives the obvious objection.** SHAP shares sum to 100, so a new feature group
taking 14.6% of the total shrinks everything else mechanically. Comparing each share against
`base x (100 - UR share) / 100`, `division` lands at 0.47 to 0.72 of what renormalisation alone
predicts in the high regime, against 0.99 to 1.01 for the Probit in the low regime. So the absorption
is real and it is specific to the high-rate period, which is exactly the shape the conjecture
predicts.

> SUGGESTED REPLACEMENT for the conjecture, promoted out of Hypotheses and Conjectures into the RQ3
> results: "The region shift under high rates substantially reflects local economic conditions rather
> than loan characteristics. Merging state-level unemployment at approval into the models cuts the
> high-regime Census-division SHAP share from 10.3% to 6.3% for Probit, 8.8% to 4.8% for Random
> Forest and 7.4% to 3.0% for XGBoost, and reduces the high-minus-low division gap by 57% to 138%.
> Because SHAP shares are normalised, I compare each share against the level implied by
> renormalisation alone: division falls to between 47% and 72% of that level in the high regime,
> against 99% to 101% in the low regime, so the absorption is specific to the high-rate period.
> Unemployment takes 10% to 15% of model reliance under high rates but only 3% to 5% under low
> rates."

**State the accuracy result alongside it, because it is the honest half.** Unemployment buys no
predictive accuracy and actively costs the tree models:

| ΔAUC from adding unemployment | high | low |
|---|---|---|
| Probit | +0.0043 | +0.0006 |
| RF | **−0.0083** | +0.0024 |
| XGB | **−0.0048** | −0.0021 |

> SUGGESTED SENTENCE: "Adding unemployment does not improve prediction, and slightly degrades the
> tree models in the high regime (Random Forest −0.008 AUC). That combination, a large share of model
> reliance with no accuracy gain, is what one expects if the region dummies were already capturing
> the same signal; the unemployment series explains what region was standing for rather than adding
> information to it."

Why this is worth the space: it converts something the paper flags as untestable into a tested
result, it explains the RQ3 finding rather than just reporting it, and it costs no revision to RQ1 or
RQ2 because nothing here moves an AUC that matters. It also lets the "Regional economic conditions"
item come out of Directions for Future Research. The other half of that item, training and testing
by region, is still not attempted.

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
11. Region-absorption table (phase 5d) — turns the paper's own conjecture into a result.
12. Stratified lender-draw table (phase 4R) — replaces the single-draw lender result and gives the
    draw-to-draw variance, which is the more useful number.

Section 12 is organised by where each change goes in the manuscript, so use that as the working
checklist and this list to decide what becomes a table.

---

*All extension phases are complete and written up. Every number here traces to `ext/output/` and
`logs/ext_*.log`; `ext/RESULTS.md` has the full tables.*
