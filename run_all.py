"""Run the full ECON 675 pipeline in order. From this folder:  python run_all.py
Needs: data/ with the three SBA 7(a) FOIA CSVs (as of 2026-06-30) and the packages in requirements.txt.
Stops on the first failure. Midterm-only scripts live in archive/."""
import subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).parent
SCRIPTS = ["01_load_and_check.py", "02_descriptives.py", "03_models.py", "05_optionB.py",
           "06_tune.py", "07_tuned.py", "08_robust.py", "09_rq3.py", "10_rq3_table.py",
           "11_rq3_seeds.py", "12_dollars.py", "13_tables.py", "14_figs.py",
           "15_loose_ends.py", "16_oot.py"]
for s in SCRIPTS:
    print(f"\n{'=' * 60}\nRunning {s}\n{'=' * 60}", flush=True)
    t = time.time()
    r = subprocess.run([sys.executable, str(HERE / s)], cwd=HERE)
    if r.returncode != 0:
        print(f"\n{s} failed. Stopping."); sys.exit(1)
    print(f"{s} done in {time.time() - t:.0f}s", flush=True)
print("\nAll scripts finished.")
