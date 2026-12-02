"""
K-fold cross-validation folds for AD/CN model selection (test set untouched).

Why: a single 30-subject validation split is too small and can be unrepresentative by chance
(on OASIS-1 the CN validation subjects happened to be older, with LOWER brain volume than the AD ones).
Instead, the train + val subjects are pooled and split into K stratified folds; every subject is
used for validation exactly once, and model selection uses the pooled out-of-fold (OOF) AUC.

The held-out test split (adcn_test.tsv) is NOT read for anything except the leakage check.

  python src/make_cv_folds.py --splits-dir data_oasis/splits --k 5 --seed 42

writes  adcn_cv{0..K-1}_train.tsv / adcn_cv{0..K-1}_val.tsv  and  cv_folds_summary.tsv
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(__file__))
from splits import check_leakage  # noqa: E402


def strata(df: pd.DataFrame, k: int) -> pd.Series:
    """label x sex x age tertile; falls back to coarser strata if a group has fewer than k subjects."""
    age_bin = pd.qcut(df["age"].rank(method="first"), 3, labels=False).astype(str)
    for s in (df["label"].astype(str) + "_" + df["sex"].astype(str) + "_" + age_bin,
              df["label"].astype(str) + "_" + age_bin,
              df["label"].astype(str)):
        if s.value_counts().min() >= k:
            return s
    return df["label"].astype(str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-dir", default="data_oasis/splits")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    d = a.splits_dir

    pool = pd.concat([pd.read_csv(f"{d}/adcn_train.tsv", sep="\t"),
                      pd.read_csv(f"{d}/adcn_val.tsv", sep="\t")]).reset_index(drop=True)
    test = pd.read_csv(f"{d}/adcn_test.tsv", sep="\t")
    assert pool["ptid"].is_unique, "train/val must hold one row per subject"

    skf = StratifiedKFold(n_splits=a.k, shuffle=True, random_state=a.seed)
    rows = []
    for k, (tr_idx, va_idx) in enumerate(skf.split(pool, strata(pool, a.k))):
        tr, va = pool.iloc[tr_idx], pool.iloc[va_idx]
        check_leakage(tr, va, test)
        tr.to_csv(f"{d}/adcn_cv{k}_train.tsv", sep="\t", index=False)
        va.to_csv(f"{d}/adcn_cv{k}_val.tsv", sep="\t", index=False)
        r = {"fold": k, "n_train": len(tr), "n_val": len(va)}
        for lab in ("CN", "AD"):
            g = va[va["label"] == lab]
            r[f"val_{lab}"] = len(g)
            r[f"val_{lab}_age"] = round(g["age"].mean(), 1)
            if "nwbv" in g and g["nwbv"].notna().any():
                r[f"val_{lab}_nwbv"] = round(g["nwbv"].mean(), 3)
        rows.append(r)

    summ = pd.DataFrame(rows)
    summ.to_csv(f"{d}/cv_folds_summary.tsv", sep="\t", index=False)
    print(f"[cv] {a.k} folds from {len(pool)} train+val subjects (test={len(test)} untouched)")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
