"""
Classical baselines on the SAME splits, saved for DeLong / McNemar comparison in evaluate.py.

  B0  logistic regression on whole-brain volume (OASIS nWBV + eTIV) + age + sex   [OASIS only]
  B1  logistic regression on hippocampal volume (L + R) + age + sex              [needs FastSurfer volumes]
  B2  linear SVM on down-sampled whole-brain voxels (light stand-in for Clinica's voxel-based SVM)

Model-selection discipline:
  --no-test   fit on TRAIN only and report VALIDATION AUC (use this while you are still tuning)
  default     fit on TRAIN+VAL and write TEST predictions (run once, when all settings are frozen)

  python src/baselines.py --train .../adcn_train.tsv --val .../adcn_val.tsv --test .../adcn_test.tsv \
      --cache-dir data_oasis/cache --out results_oasis/baseline_preds.csv [--no-test]
"""
from __future__ import annotations

import os as _os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, os.path.dirname(__file__))
from dataset import load_ras, zscore_brain  # noqa: E402

LAB = {"sMCI": 0, "pMCI": 1, "CN": 0, "AD": 1}


def labels(df):
    y = df["label"].map(LAB)
    if y.isna().any():
        raise SystemExit(f"unknown labels: {sorted(df.loc[y.isna(), 'label'].unique())}")
    return y.values.astype(int)


def has(df, cols):
    return set(cols) <= set(df.columns) and df[cols].notna().all().all()


def voxels(df, size=48, cache_dir=None):
    X = []
    for p in df["image_path"]:
        v = torch.from_numpy(load_ras(p, cache_dir)[0])[None, None]
        v = F.interpolate(v, size=(size,) * 3, mode="trilinear", align_corners=False)[0]
        X.append(zscore_brain(v).flatten().numpy())
    return np.stack(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--no-test", action="store_true", help="tuning mode: fit on train, report validation only")
    ap.add_argument("--skip-svm", action="store_true")
    ap.add_argument("--out", default="results/baseline_preds.csv")
    a = ap.parse_args()

    tr_df, va_df, te_df = (pd.read_csv(p, sep="\t") for p in (a.train, a.val, a.test))
    if a.no_test:
        fit_df, eval_df, tag = tr_df, va_df, "VALIDATION"
    else:
        fit_df, eval_df, tag = pd.concat([tr_df, va_df]), te_df, "TEST"
    yfit, yev = labels(fit_df), labels(eval_df)
    out = pd.DataFrame({"ptid": eval_df["ptid"]})

    def lr_baseline(name, cols):
        if not has(fit_df, cols) or not has(eval_df, cols):
            print(f"[{name}] skipped: columns {cols} missing")
            return
        m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
        m.fit(fit_df[cols].values, yfit)
        out[name] = m.predict_proba(eval_df[cols].values)[:, 1]
        print(f"[{name}] {tag} AUC {roc_auc_score(yev, out[name]):.3f}")

    lr_baseline("brain_volume_lr", ["nwbv", "etiv", "age", "sex"])
    lr_baseline("hippo_volume_lr", ["hippo_l", "hippo_r", "age", "sex"])

    if not a.skip_svm:
        Xf, Xe = voxels(fit_df, cache_dir=a.cache_dir), voxels(eval_df, cache_dir=a.cache_dir)
        b2 = make_pipeline(StandardScaler(), CalibratedClassifierCV(
            LinearSVC(C=1e-3, class_weight="balanced", max_iter=5000), cv=3))
        b2.fit(Xf, yfit)
        out["voxel_svm"] = b2.predict_proba(Xe)[:, 1]
        print(f"[voxel_svm] {tag} AUC {roc_auc_score(yev, out['voxel_svm']):.3f}")

    if a.no_test:
        print("[baselines] tuning mode: validation only, no test predictions written")
        return
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"[baselines] wrote {a.out}")


if __name__ == "__main__":
    main()
