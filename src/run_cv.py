"""
Run all K cross-validation folds one after another, then print the CV summary.
Safe to restart: folds that already finished (done.json present) are skipped, and an unfinished fold
continues from its last completed epoch (last.pt). If a fold crashes, it is resumed automatically
(up to --retries times). If the terminal is closed or the laptop restarts, run the same command again.

  python src/run_cv.py --config configs/oasis_v2.yaml --seed 0
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/oasis_v2.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="default: all folds found")
    ap.add_argument("--retries", type=int, default=3, help="automatic resume attempts after a crash")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    d, out = cfg["splits_dir"], cfg["out_dir"]
    k = len(glob.glob(os.path.join(d, "adcn_cv*_val.tsv")))
    if not k:
        sys.exit(f"no CV folds in {d}: run  python src/make_cv_folds.py --splits-dir {d}  first")
    folds = a.folds if a.folds is not None else list(range(k))

    for f in folds:
        run = os.path.join(out, f"adcn_cv{f}_seed{a.seed}")
        if os.path.exists(os.path.join(run, "done.json")):
            print(f"[run_cv] fold {f}: already finished, skipping")
            continue
        print(f"\n[run_cv] ===== fold {f}/{k - 1}, seed {a.seed} =====", flush=True)
        cmd = [sys.executable, os.path.join(HERE, "train.py"), "--config", a.config,
               "--stage", "adcn", "--cv", "--fold", str(f), "--seed", str(a.seed), "--resume"]
        for attempt in range(1, a.retries + 2):
            r = subprocess.run(cmd)
            if r.returncode == 0:
                break
            print(f"[run_cv] fold {f} crashed (exit {r.returncode}), attempt {attempt}; "
                  f"resuming from the last saved epoch...", flush=True)
            time.sleep(10)
        else:
            sys.exit(f"[run_cv] fold {f} failed {a.retries + 1} times; fix the error and rerun - progress is kept")

    subprocess.run([sys.executable, os.path.join(HERE, "cv_summary.py"), "--runs", out,
                    "--splits-dir", d, "--seed", str(a.seed),
                    "--selection", cfg["train"].get("selection", "best")])


if __name__ == "__main__":
    main()
