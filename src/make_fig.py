"""
Regenerate Figure 4.2 of the report: v1 training curves for the five seeds.
(a) validation AUC per epoch, (b) training loss per epoch.

Reads the per-epoch history written by train.py:
    <runs-dir>/adcn_seed{0..4}/history.csv   (columns: epoch, loss, val_auc, ...)

Usage (from the project folder on the laptop):
    python src/plot_training_curves.py --runs-dir runs_oasis --out fig_4_2_training_curves.png

Seeds whose history.csv is missing are skipped with a warning, so the script also runs
on a single seed.
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

COLOURS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs_oasis", help="folder holding adcn_seed0..4 (v1 runs)")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="fig_4_2_training_curves.png")
    a = ap.parse_args()

    fig, (ax_auc, ax_loss) = plt.subplots(1, 2, figsize=(11, 4.2))
    used = 0
    for seed in a.seeds:
        path = os.path.join(a.runs_dir, f"adcn_seed{seed}", "history.csv")
        if not os.path.exists(path):
            print(f"[warn] missing {path}, seed {seed} skipped")
            continue
        h = pd.read_csv(path)
        c = COLOURS[seed % len(COLOURS)]
        ax_auc.plot(h["epoch"], h["val_auc"], color=c, lw=1.2, label=f"seed {seed}")
        ax_loss.plot(h["epoch"], h["loss"], color=c, lw=1.2, label=f"seed {seed}")
        used += 1
    if not used:
        raise SystemExit("no history.csv found - check --runs-dir")

    ax_auc.axhline(0.5, color="grey", ls="--", lw=0.8)
    ax_auc.set(title="(a) Validation AUC per epoch (n = 30)", xlabel="Epoch", ylabel="Validation AUC")
    ax_loss.set(title="(b) Training loss per epoch", xlabel="Epoch", ylabel="Training loss (BCE)")
    for ax in (ax_auc, ax_loss):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(a.out, dpi=200)
    print(f"[fig 4.2] wrote {a.out} from {used} seed(s)")


if __name__ == "__main__":
    main()