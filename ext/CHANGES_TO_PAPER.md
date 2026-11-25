# What the extensions mean for the paper

The paper itself is not edited by anything in `ext/`. This file says which claims hold, which need
rewording, and what to add.

## Important limitation of this file

**The manuscript is not in this repo.** The only machine-readable record of what the paper claims is
the FROZEN results block in `CLAUDE.md` plus the tables in `output/`. So the "current claim" column
below is the claim **as recorded in CLAUDE.md**, not a quotation from the paper.

I have not invented any quotations. To do the old-wording / new-wording pass the plan asks for, I
need the manuscript (`.tex`, `.docx`, whatever it is) in the repo or a path to it. Drop it in and I
will redo this file with exact sentences marked up.

Everything else below (the numbers, the verdicts, the suggested replacement claims) is complete and
does not depend on having the manuscript.

---

## Summary: what survived and what did not

| # | Claim as recorded in CLAUDE.md | Verdict |
|---|---|---|
| 1 | Model sample 445,952; high test 18,973 / 484; low test 114,813 / 1,911; train 44,270 each | **Holds exactly** |
| 2 | Probit AUC high 0.767, low 0.776; RF 0.786 / 0.786; XGB 0.784 / 0.786 | **Holds exactly** |
| 3 | RF−Probit edge: high +0.020 [0.011, 0.029], low +0.010 [0.005, 0.016] | **Holds for this split, but overstates the average split by 20 to 30%** |
| 4 | RF−Probit high−low +0.009 [−0.0004, 0.021] | **Needs rewording. Not significant, and sign flips in a quarter of seeds against a flexible benchmark** |
| 5 | ML (RF, XGB) beats the Probit at predicting 3-year default | **Holds in the high regime. Does NOT hold in the low regime against a flexible benchmark** |
| 6 | Robustness (low = 2010-15): RF high−low +0.012 [0.001, 0.024] | **Holds exactly** |
| 7 | Out-of-time: drops Probit −0.037, RF −0.049, XGB −0.041 to −0.043 | **Holds exactly** |
| 8 | `term` dropped for leakage | **Holds, and now has direct evidence** (phase 7b) |
| 9 | XGB can differ in the 3rd decimal across machines | **Holds, and is understated: the CV grid moves up to 0.0037 and SHAP shares up to 1.7 pp** |
| 10 | The edge is bigger in the high-rate regime (RQ2) | **Mixed. Stronger under fair matching, weaker across splits. See below** |

---

## 1. The claim that has to change: "ML beats Probit" is regime-specific

The paper's benchmark is linear in the index. Give the Probit B-splines on `rate` and
`log_loan_amt` plus three interactions, pick the flexibility by CV on training data only, and a large
part of the gap disappears.

| | paper's Probit | flexible benchmark | RF | gap closed |
|---|---|---|---|---|
| high AUC | 0.7669 | 0.7741 | 0.7864 | **36%** |
| low AUC | 0.7758 | 0.7813 | 0.7858 | **55%** |

| edge | paper's claim | against a flexible benchmark |
|---|---|---|
| RF − benchmark, high | +0.020 [0.011, 0.029] | +0.0124 [+0.0045, +0.0208] |
| RF − benchmark, low | +0.010 [0.005, 0.016] | **+0.0045 [−0.0005, +0.0093]** |

**Suggested replacement claim.** Something like: tree ensembles beat a linear-index Probit in the
high-rate regime by about 0.012 AUC, and roughly a third of the raw gap against the paper's Probit is
attributable to functional form rather than to machine learning. In the low-rate regime the advantage
is not statistically distinguishable from what a flexible linear index achieves.

**Why this is worth doing rather than resisting.** It is a stronger paper. "ML wins because our
benchmark was too rigid" is the first thing a referee will try, and the answer is now pre-empted with
a pre-registered design and three flexible benchmarks that agree within 0.0005 AUC.

**Table to add.** The phase 1 AUC table and edge table from `ext/RESULTS.md`, plus the CV table that
chose the spline df, so it is visible that nothing was tuned on test.

---

## 2. The claim to soften: the magnitudes are seed-dependent

Seed 42 is a favourable split. Of 20 seeds it gives the **worst** high-regime Probit AUC
(rank 1 / 20) and the second worst low-regime Probit, while RF and XGB sit mid-pack.

| quantity | paper | 20-seed mean | percentile of seed 42 |
|---|---|---|---|
| RF − Probit high | +0.0195 | +0.0158 | 85th |
| XGB − Probit high | +0.0173 | +0.0133 | 90th |
| RF − Flex Probit high | +0.0124 | +0.0091 | 85th |

**Suggested change.** Report the 20-seed mean and SD next to the seed-42 number, or move to the
20-seed mean as the headline and keep seed 42 only for exact reproducibility. Either way the paper
should state that a single 70/30 split overstates the gain by 20 to 30 percent here.

**Sentence to add to the methods or robustness section.** Something like: because a single random
split is itself a draw, we repeat the whole procedure over 20 seeds and report the mean and spread;
the seed used for the main tables is at the 85th percentile of the edge distribution.

**What does not need softening.** RF beats the plain Probit in 20 of 20 seeds in both regimes. The
ranking of models is stable; only the size of the gap moves.

---

## 3. The claim that is genuinely mixed: RQ2, the regime difference

This one pulls in two directions and the paper has to say so.

| design | RF−Probit high−low | notes |
|---|---|---|
| paper, seed 42, unmatched | +0.0095 [−0.0004, +0.0207] | CI includes zero |
| 20 seeds, unmatched | +0.0071 (sd .0046) | 18/20 positive |
| 20 seeds, unmatched, flexible benchmark | +0.0048 (sd .0051) | **16/20 positive** |
| seed 42, fair matched, 10 draws | +0.0120 | 10/10 positive |
| fair matched at 737 events | +0.0048 | 7/10 positive |

Against the paper: the difference is not statistically significant on the paper's own design, and
against a flexible benchmark a quarter of seeds give the wrong sign.

For the paper: once the two regimes are matched on loans, defaults, base rate and feature set, the
difference **grows**, and for XGBoost it becomes significant:

| contrast, fair matched, matched test | estimate |
|---|---|
| XGB − Probit high−low | **+0.0135 [+0.0019, +0.0258]** |
| XGB − Flex Probit high−low | **+0.0137 [+0.0042, +0.0230]** |

In the paper XGB's high−low is +0.007 [−0.002, +0.017], not significant.

**An asymmetry the paper never mentions and should.** The paper size-matches the two training sets on
loans (44,270 each) but not on defaults: 1,129 high against 737 low, and base rates 2.55% against
1.66%. The high and low design matrices also differ by two columns because of the `fix_high`
separation fix. So the published high-versus-low comparison is not a clean one.

**Suggested replacement claim.** Report the matched-sample result as the primary RQ2 evidence and the
unmatched one as the raw comparison. State that the regime gap is larger when both regimes are given
the same number of defaults to learn from, that it is positive in every replicate at the high anchor,
and that it is significant for XGBoost but not for Random Forest.

**Table to add.** The phase 1F matching table (what was equalised) and the two-anchor edge table.

**Pending.** `32_fair_seeds.py` runs the fair matched design over the same 20 seeds so the matching
and the split both vary. That is the number that should actually be quoted for RQ2, and it is not in
yet. Do not finalise this section until it lands.

---

## 4. A finding that helps, and is free: the paper's own tuning handicapped it

The 1-SE rule picks RF `min_samples_leaf` 200 for the low regime, because it is tuned on a sample
with only 737 defaults. Matched to 1,129 defaults it picks 10, and low-regime RF AUC rises from
0.7858 to 0.7916.

**Sentence to add.** Worth a line in the robustness discussion: hyperparameters selected on an
event-poor sample understate what the model can do, and the low-regime RF in the main tables is
conservative for that reason.

---

## 5. Reproducibility caveats to tighten

The current caveat says XGBoost can differ in the third decimal across machines. True but
understated, and one part is wrong.

| what | reality |
|---|---|
| XGB CV grid | 44 of 48 cells differ, max 0.0037 |
| XGB tuned test AUC | reproduced exactly here (0.784 / 0.786) |
| XGB grouped SHAP shares | up to 1.7 pp, ranks up to 2 places |
| Probit and RF | bit-identical, AMEs differ only at 1e-14 |

**Two things to fix.**

1. The reproduction of the tuned XGB AUC is partly luck of the 1-SE margin: the CV grid does not
   reproduce, but the rule still lands on depth 2 / 200 trees. Do not present XGB as stable because
   the final number matched.
2. `logs/steps_05_to_16.log` in the repo records tuned XGB **0.785 / 0.785** with edges +0.018 /
   +0.009, not the 0.784 / 0.786 the paper quotes. That archived log is from a different machine than
   the published figures. Either regenerate it or label it, so the replication package is internally
   consistent.

**Add to the caveat.** That XGB-based SHAP rankings are not stable across platforms to better than
about 2 pp, so any claim resting on the exact ordering of mid-table SHAP shares should be hedged. The
region result does not depend on this: RF's `division` share is 8.8% high against 2.5% low and is
bit-identical.

---

## 6. A limitation the paper should state outright

**There is no second high-rate episode available in this data.** `InitialInterestRate` is 100%
missing for approvals 2004 to 2007 and 89.1% missing in 2008, becoming usable only from 2009. Since
`rate` is the second most important feature in every model, the 2004-06 hiking cycle cannot be
modelled with the paper's specification at all.

**Sentence to add to limitations.** Something like: the high-rate evidence rests on a single episode
(Mar 2022 to Jun 2023) because the SBA FOIA files do not report an initial interest rate before 2008,
so the 2004-06 tightening cycle cannot be studied with this specification.

`31_episode2_model.py` compares the two episodes on the feature set that exists in both, without
`rate`. Those results are reported against no-rate baselines only and are never comparable to the
paper's headline numbers.

---

*Sections for phases 3-alt, 4, 5 and the rest of 7 are added as those results land.*
