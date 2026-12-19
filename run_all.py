"""Relaunches task_1_fast.py until Task 1 is finished. Run with:  python run_all.py

Each launch trains at most one epoch (EXIT_AFTER_EPOCH=1) so memory is released between epochs;
progress is saved after every epoch and finished trials are skipped automatically.
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUMMARY = HERE / "results_m2_task1" / "task1_final_summary.json"
MAX_LAUNCHES = 80
MAX_CONSECUTIVE_FAILURES = 4  # stop instead of looping forever on a real bug

env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", EXIT_AFTER_EPOCH="1")
env.pop("HF_HUB_OFFLINE", None)
env.pop("EXIT_AFTER_TRIAL", None)

failures = 0
for launch in range(1, MAX_LAUNCHES + 1):
    if SUMMARY.exists():
        print("Task 1 finished:", SUMMARY, flush=True)
        break
    print(f"\n===== launch {launch} =====", flush=True)
    code = subprocess.call([sys.executable, "-u", str(HERE / "task_1_fast.py")], cwd=str(HERE), env=env)
    if code in (0, 3):      # 3 = deliberate exit after an epoch was saved
        failures = 0
    else:
        failures += 1
        print(f"Launch ended with error code {code} ({failures}/{MAX_CONSECUTIVE_FAILURES})", flush=True)
        if failures >= MAX_CONSECUTIVE_FAILURES:
            print("Too many consecutive failures; stopping. Check the traceback above.", flush=True)
            break
else:
    print("Reached the launch limit; run again to continue.")
