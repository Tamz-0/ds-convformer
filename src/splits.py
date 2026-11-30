"""
Subject-level splits + automatic leakage checker.

1. Hold out a stratified test set of MCI subjects (never touched until the end).
2. Stratified K-fold on the remaining MCI subjects (train / val per fold).
3. AD/CN pre-training set = all AD/CN subjects MINUS every MCI test subject.
4. check_leakage() asserts all of the above and stops the run on any violation.

Usage:
  python src/splits.py --mci data/labels/mci.tsv --adcn data/labels/adcn.tsv --out data/splits
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


class LeakageError(RuntimeError):
    pass


def _strata(df: pd.DataFrame) -> pd.Series:
    # stratify on label x sex x age tertile (falls back to label if groups are too small)
    age_bin = pd.qcut(df["age"].rank(method="first"), 3, labels=False) if df["age"].notna().all() else 0
    s = df["label"].astype(str) + "_" + df["sex"].astype(str) + "_" + pd.Series(age_bin, index=df.index).astype(str)
    if s.value_counts().min() < 6:
        s = df["label"].astype(str)
    return s


def make_splits(mci: pd.DataFrame, adcn: pd.DataFrame, test_frac=0.2, k=5, seed=42):
    assert mci["ptid"].is_unique, "MCI table must have one row (baseline scan) per subject"
    trval, test = train_test_split(mci, test_size=test_frac, random_state=seed, stratify=_strata(mci))
    trval, test = trval.reset_index(drop=True), test.reset_index(drop=True)

    folds = []
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for tr_idx, va_idx in skf.split(trval, _strata(trval)):
        folds.append((trval.iloc[tr_idx].reset_index(drop=True), trval.iloc[va_idx].reset_index(drop=True)))

    # AD/CN pre-training: remove ANY subject that is in the MCI test set
    pre = adcn[~adcn["ptid"].isin(test["ptid"])].reset_index(drop=True)
    pre_tr, pre_va = train_test_split(pre, test_size=0.15, random_state=seed, stratify=pre["label"])
    return {"test": test, "folds": folds, "pre_train": pre_tr.reset_index(drop=True),
            "pre_val": pre_va.reset_index(drop=True)}


def check_leakage(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame,
                  pretrain: pd.DataFrame | None = None, external: pd.DataFrame | None = None,
                  ssl: pd.DataFrame | None = None) -> None:
    """Raise LeakageError on any violation. Call before every training run."""
    errs = []
    s_tr, s_va, s_te = set(train["ptid"]), set(val["ptid"]), set(test["ptid"])
    for a, b, name in [(s_tr, s_va, "train/val"), (s_tr, s_te, "train/test"), (s_va, s_te, "val/test")]:
        if a & b:
            errs.append(f"{name} share {len(a & b)} subjects, e.g. {sorted(a & b)[:3]}")
    for df, name in [(train, "train"), (val, "val"), (test, "test")]:
        if not df["ptid"].is_unique:
            errs.append(f"{name} has repeated subjects (only one baseline scan per subject allowed)")
        if "session" in df and (df["session"].astype(str) != "ses-M000").any():
            errs.append(f"{name} contains non-baseline sessions")
    if pretrain is not None and set(pretrain["ptid"]) & s_te:
        errs.append(f"pre-training set contains {len(set(pretrain['ptid']) & s_te)} MCI test subjects")
    if ssl is not None and set(ssl["ptid"]) & s_te:
        errs.append("self-supervised set contains MCI test subjects")
    if external is not None:
        overlap = set(external["ptid"]) & (s_tr | s_va)
        if overlap:
            errs.append(f"external set overlaps training subjects: {sorted(overlap)[:3]}")
    if errs:
        raise LeakageError("LEAKAGE CHECK FAILED:\n  - " + "\n  - ".join(errs))
    print(f"[leakage] OK  train={len(s_tr)} val={len(s_va)} test={len(s_te)}"
          + (f" pretrain={pretrain['ptid'].nunique()}" if pretrain is not None else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mci", required=True)
    ap.add_argument("--adcn", required=True)
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    mci = pd.read_csv(a.mci, sep="\t")
    adcn = pd.read_csv(a.adcn, sep="\t")
    sp = make_splits(mci, adcn, a.test_frac, a.k, a.seed)
    os.makedirs(a.out, exist_ok=True)
    sp["test"].to_csv(f"{a.out}/mci_test.tsv", sep="\t", index=False)
    sp["pre_train"].to_csv(f"{a.out}/adcn_train.tsv", sep="\t", index=False)
    sp["pre_val"].to_csv(f"{a.out}/adcn_val.tsv", sep="\t", index=False)
    for i, (tr, va) in enumerate(sp["folds"]):
        tr.to_csv(f"{a.out}/mci_fold{i}_train.tsv", sep="\t", index=False)
        va.to_csv(f"{a.out}/mci_fold{i}_val.tsv", sep="\t", index=False)
        check_leakage(tr, va, sp["test"], pretrain=pd.concat([sp["pre_train"], sp["pre_val"]]))
    summary = {
        "test": sp["test"]["label"].value_counts().to_dict(),
        "pretrain": sp["pre_train"]["label"].value_counts().to_dict(),
        "folds": [tr["label"].value_counts().to_dict() for tr, _ in sp["folds"]],
        "seed": a.seed,
    }
    with open(f"{a.out}/summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=int)
    print(json.dumps(summary, indent=2, default=int))


if __name__ == "__main__":
    main()
