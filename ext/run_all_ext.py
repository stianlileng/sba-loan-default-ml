"""Rerun every extension script in ext/, in dependency order.

From the project root:   python ext/run_all_ext.py

Prerequisites:
  1. `python run_all.py` has been run, so these exist in the project root:
     sba7a_clean.csv, model_data.pkl, optionB_results.pkl,
     optionB_tuned_results.pkl, rq3_models.pkl, and output/tuned_params.json
  2. The packages in requirements.txt
  3. For 27_real_dollars.py only: data_ext/fred/CPIAUCNS.csv
     (download: https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCNS)
  4. For 31_episode2_model.py only: the three raw FOIA CSVs in data/

Nothing here writes to output/ or touches scripts 01 to 16. All results land in
ext/output/ and all console output is mirrored to logs/ext_*.log.

Stops on the first failure unless you pass --keep-going.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# (script, log name, what it does)
STEPS = [
    ("21_flex_benchmarks.py", "ext_phase1",
     "Phase 1: flexible Probit / Logit / L2 benchmarks on the paper's split"),
    ("22_fair_design.py", "ext_phase1f",
     "Phase 1F: fair matched design (equal loans, defaults, features, test precision)"),
    ("23_seeds.py", "ext_phase2",
     "Phase 2: 20-seed check plus a 3-seed retune"),
    ("24_episode2_diag.py", "ext_phase3diag",
     "Phase 3a: data quality for approvals 2004 to 2008"),
    ("25_validation.py", "ext_phase4",
     "Phase 4: time split and lender split, both matchings, clustered CIs"),
    ("26_metrics.py", "ext_phase5",
     "Phase 5a/5b: Brier, log loss, PR-AUC, calibration, Platt and isotonic"),
    ("27_real_dollars.py", "ext_phase5c",
     "Phase 5c: dollar table deflated to 2026-06 with CPIAUCNS"),
    ("28_inference.py", "ext_phase7inf",
     "Phase 7c/7d/7g: DeLong SEs and lender-clustered CIs"),
    ("29_leakage_composition.py", "ext_phase7leak",
     "Phase 7b/7e: leakage audit and low-regime composition"),
    ("30_alt_default.py", "ext_phase7f",
     "Phase 7f: 12, 24 and 36 month default windows"),
    ("31_episode2_model.py", "ext_phase3alt",
     "Phase 3-alt: both high-rate episodes on the no-rate common feature set"),
    ("32_fair_seeds.py", "ext_phase1fs",
     "Phase 1F x 2: the fair matched design over 20 split seeds (headline estimate)"),
    ("33_local_conditions.py", "ext_phase5d",
     "Phase 5d: state unemployment against the region shift (needs data_ext/fred/)"),
    ("34_crossgroup.py", "ext_phase3alt_cg",
     "Phase 3-alt cross-group edge differences (reads phase3alt_edges.csv)"),
    ("35_prauc_ci.py", "ext_phase5e",
     "Phase 5e: bootstrap CIs for the PR-AUC gaps (reads phase1_preds.pkl)"),
    ("36_validation_redo.py", "ext_phase4r",
     "Phase 4R: the pre-registered retune, plus a stratified repeated lender split"),
]

PREREQS = ["sba7a_clean.csv", "model_data.pkl", "optionB_results.pkl",
           "optionB_tuned_results.pkl", "output/tuned_params.json"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-going", action="store_true",
                    help="run the remaining steps even if one fails")
    ap.add_argument("--only", nargs="*", default=None,
                    help="run only these scripts (prefix match, e.g. 21 28)")
    args = ap.parse_args()

    missing = [p for p in PREREQS if not (ROOT / p).exists()]
    if missing:
        print("Missing prerequisites from run_all.py:")
        for m in missing:
            print("   ", m)
        print("\nRun `python run_all.py` first.")
        return 1

    (ROOT / "logs").mkdir(exist_ok=True)
    (HERE / "output").mkdir(exist_ok=True)

    steps = STEPS
    if args.only:
        steps = [s for s in STEPS if any(s[0].startswith(p) for p in args.only)]
        if not steps:
            print("--only matched nothing")
            return 1

    failed = []
    for script, logname, what in steps:
        path = HERE / script
        if not path.exists():
            print(f"\n!! {script} not found, skipping ({what})")
            failed.append(script)
            continue
        log = ROOT / "logs" / f"{logname}.log"
        print(f"\n{'=' * 78}\n{script}\n  {what}\n  log -> logs/{logname}.log\n{'=' * 78}",
              flush=True)
        t = time.time()
        with open(log, "w") as fh:
            r = subprocess.run([sys.executable, "-u", str(path)], cwd=ROOT,
                               stdout=fh, stderr=subprocess.STDOUT)
        dt = time.time() - t
        if r.returncode != 0:
            print(f"{script} FAILED after {dt:.0f}s. Last lines of logs/{logname}.log:")
            try:
                print("".join(open(log).readlines()[-25:]))
            except OSError:
                pass
            failed.append(script)
            if not args.keep_going:
                print("Stopping. Pass --keep-going to continue past failures.")
                return 1
        else:
            print(f"{script} done in {dt:.0f}s", flush=True)

    print(f"\n{'=' * 78}")
    if failed:
        print("Finished with failures:", ", ".join(failed))
        return 1
    print("All extension scripts finished.")
    print("Results in ext/output/, write-ups in ext/RESULTS.md and ext/CHANGES_TO_PAPER.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
