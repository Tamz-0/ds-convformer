"""
Summarise K-fold cross-validation runs (model selection metric = pooled out-of-fold AUC).

  python src/cv_summary.py --runs runs_oasis_v2 --splits-dir data_oasis/splits [--seed 0]

Reports, per configuration (run directory):
  * per-fold best validation AUC and best epoch
  * pooled out-of-fold (OOF) AUC over all train+val subjects, with a bootstrap 95% CI
  * the same OOF AUC for the brain-volume logistic-regression baseline on the SAME folds
Compare configurations by OOF AUC; open the test set only after the configuration is frozen.
"""
from __future__ import annotations

import os as _os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LAB = {"CN": 0, "AD": 1, "sMCI": 0, "pMCI": 1}


def boot_auc(y, p, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            vals.append(roc_auc_score(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def baseline_oof(splits_dir, k, cols=("nwbv", "etiv", "age", "sex")):
    preds = []
    for f in range(k):
        tr = pd.read_csv(f"{splits_dir}/adcn_cv{f}_train.tsv", sep="\t")
        va = pd.read_csv(f"{splits_dir}/adcn_cv{f}_val.tsv", sep="\t")
        cols_ok = [c for c in cols if c in tr and tr[c].notna().all() and va[c].notna().all()]
        if len(cols_ok) < len(cols):
            return None
        m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
        m.fit(tr[list(cols)].values, tr["label"].map(LAB).values)
        preds.append(pd.DataFrame({"ptid": va["ptid"], "label": va["label"].map(LAB).values,
                                   "prob": m.predict_proba(va[list(cols)].values)[:, 1], "fold": f}))
    return pd.concat(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="one or more run directories (one per config)")
    ap.add_argument("--splits-dir", default="data_oasis/splits")
    ap.add_argument("--seed", type=int, default=None, help="only this seed (default: all seeds, averaged)")
    ap.add_argument("--selection", default="best", choices=["best", "last"],
                    help="which per-fold AUC to average: best epoch (early stopping) or final epoch")
    a = ap.parse_args()

    k = len(glob.glob(f"{a.splits_dir}/adcn_cv*_val.tsv"))
    assert k, f"no CV folds in {a.splits_dir} - run make_cv_folds.py first"

    b = baseline_oof(a.splits_dir, k)
    if b is not None:
        y, p = b["label"].values, b["prob"].values
        lo, hi = boot_auc(y, p)
        per = [roc_auc_score(g["label"], g["prob"]) for _, g in b.groupby("fold")]
        print(f"\n[baseline brain_volume_lr]  OOF AUC {roc_auc_score(y, p):.3f} [{lo:.3f}-{hi:.3f}]  "
              f"per-fold {' '.join(f'{v:.3f}' for v in per)}")

    for run_dir in a.runs:
        seed_glob = f"seed{a.seed}" if a.seed is not None else "seed*"
        dirs = sorted(glob.glob(os.path.join(run_dir, f"adcn_cv*_{seed_glob}")))
        if not dirs:
            print(f"\n[{run_dir}] no CV runs found")
            continue
        rows, oof = [], []
        for dd in dirs:
            name = os.path.basename(dd)
            fold = int(name.split("_cv")[1].split("_")[0])
            seed = int(name.split("seed")[1])
            done = os.path.exists(os.path.join(dd, "done.json"))
            h = pd.read_csv(os.path.join(dd, "history.csv")) if os.path.exists(os.path.join(dd, "history.csv")) else None
            r = {"fold": fold, "seed": seed, "finished": done}
            if h is not None and len(h):
                i = h["val_auc"].idxmax()
                r.update(best_val_auc=round(h.loc[i, "val_auc"], 3), best_epoch=int(h.loc[i, "epoch"]),
                         final_val_auc=round(h["val_auc"].iloc[-1], 3), epochs_run=len(h))
            rows.append(r)
            vp = os.path.join(dd, "val_preds.csv")
            if os.path.exists(vp):
                oof.append(pd.read_csv(vp).assign(fold=fold, seed=seed))
        tab = pd.DataFrame(rows).sort_values(["seed", "fold"])
        print(f"\n[{run_dir}]")
        print(tab.to_string(index=False))
        if not oof:
            continue
        oof = pd.concat(oof)
        # average logits over seeds per subject, then pooled AUC over all out-of-fold subjects
        g = oof.groupby("ptid").agg(label=("label", "first"), logit=("logit", "mean"), fold=("fold", "first"))
        n_folds_done = g["fold"].nunique()
        y, p = g["label"].values, 1 / (1 + np.exp(-g["logit"].values))
        lo, hi = boot_auc(y, p)
        per = tab["best_val_auc" if "last" not in a.selection else "final_val_auc"].dropna()
        print(f"  pooled OOF AUC {roc_auc_score(y, p):.3f} [{lo:.3f}-{hi:.3f}] on {len(g)} subjects "
              f"({n_folds_done}/{k} folds)   mean per-fold AUC {per.mean():.3f} ± {per.std():.3f}")
        if n_folds_done < k:
            print("  NOTE: not all folds finished - this number is provisional")
        out = os.path.join(run_dir, "cv_summary.json")
        with open(out, "w") as f:
            json.dump({"oof_auc": roc_auc_score(y, p), "ci": [lo, hi], "n": int(len(g)),
                       "folds_done": int(n_folds_done), "per_fold": tab.to_dict("records")}, f, indent=2)
        g.reset_index().to_csv(os.path.join(run_dir, "oof_preds.csv"), index=False)
        print(f"  wrote {out} and oof_preds.csv")


if __name__ == "__main__":
    main()
