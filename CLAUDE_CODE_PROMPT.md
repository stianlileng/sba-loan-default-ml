Read CLAUDE.md first. Then do the plan below, phase by phase. This is a research paper, so correctness and honesty matter more than speed. Don't touch the frozen results or scripts 01 to 16.

## Phase 0: baseline
1. Create a virtual environment from `requirements.txt`. Put the three SBA CSVs in `data/` (ask me if they're missing). Run `python run_all.py` and confirm it reproduces the frozen numbers in CLAUDE.md. Tell me whether XGBoost matches the paper to the third decimal on this machine (it differed by about 0.001 to 0.002 on a Linux machine).
2. `git init`, commit the baseline, tag it `baseline`, and create a branch `extensions`.
3. Make `ext/` and write `ext/PREREG.md` with the design for phases 1 to 5 (below). Commit it before running anything new. Show me the PREREG file and wait for my OK.

## Phase 1: stronger benchmark (biggest threat to the paper's claim)
- Flexible Probit: B-splines on `rate` and `log_loan_amt`, plus interactions (rate x variable_rate, rate x log_loan_amt, log_loan_amt x collateral). Pick spline df from {3,4,5,6} by 5-fold CV AUC on the training set only.
- Logit (plain) and an L2-penalized Logit on the same expanded features (penalty by CV).
- Same train/test sets and the same paired bootstrap (1,000 draws, seed 42) as the paper. Report AUC and edge (ML minus each benchmark) for high and low, plus high minus low.
- Question to answer: does ML still beat the best linear-index model?

## Phase 2: randomness
- Repeat the whole split + size-matched low draw over 20 seeds with the tuned hyperparameters held fixed (retune on 3 seeds as a check). For Probit, flexible Probit, RF, XGB.
- Report mean, SD, min, max of each edge and the high-minus-low difference, and how many seeds are positive. Record the platform and library versions in the output.

## Phase 3: second high-rate episode
- Check `initialinterestrate` coverage and quality for 2004 to 2008 (missingness, fixed vs variable, business-age labels, program codes).
- Propose a window for the 2004 to 2006 hiking cycle (loans must have a full 36-month window; use approval dates and the fed funds path). Write it in PREREG.md and STOP for my approval before modeling.
- After approval: train and test within the new episode; pool both high-rate episodes; test cross-episode transfer (train on one, test on the other). Same models, same tuning rules (CV on train only).

## Phase 4: better validation
- Time split within each regime: train on the earliest 70% by approval date, test on the latest 30%.
- Lender split: group by `bankfdicnumber` (fall back to `bankname` when missing), about 70/30 by lender. Bootstrap by lender cluster for the CIs.
- Compare edges to the random-split edges from the paper.

## Phase 5: other metrics
- Brier score, log loss, PR-AUC, and calibration curves for every model in each regime. Also versions calibrated on training folds (Platt or isotonic), since class weighting makes RF and XGB predict about 44% default.
- Real dollars: deflate loan amounts and charge-offs with CPI (ask me before downloading from FRED), then redo the dollar table (`12_dollars.py` logic) in real terms.
- Optional if time: add state-level unemployment by state and approval month (ask before downloading) and test whether the region shift in SHAP survives.

## Phase 6: wrap-up
- `ext/RESULTS.md`: one table per phase, paper-ready, with a plain-English reading of each. Include everything that goes against the paper's story.
- `ext/CHANGES_TO_PAPER.md`: which paper claims hold, which need rewording, which tables or sentences to add. Quote old and new wording. Do not edit the paper itself.
- Add `ext/run_all_ext.py` that reruns everything in `ext/` in order, and update `README.md`.
- Launch a fresh subagent to audit `ext/` (leakage, seeds, test-set tuning, numbers match the logs) and fix or report what it finds.

Work in order, commit after each phase, and send me a short summary after each one (what you did, the key numbers, anything surprising). Keep long jobs in the background with logs.
