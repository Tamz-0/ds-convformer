"""
Prepare OASIS-1 (cross-sectional) for DS-ConvFormer: labels + leakage-safe subject-level splits.

  python src/oasis_prepare.py --oasis-root . --out data_oasis

Looks for every  oasis_cross-sectional_disc*/disc*/OAS1_xxxx_MR1  folder under --oasis-root and uses
the atlas-registered, skull-stripped, bias-corrected scan that OASIS already provides:
  PROCESSED/MPRAGE/T88_111/OAS1_xxxx_MR1_mpr_n4_anon_111_t88_masked_gfc.img
so no Clinica preprocessing is needed.

Labels (Clinical Dementia Rating):  CDR 0 -> CN,  CDR >= 0.5 -> AD (very mild to moderate dementia).
Only subjects aged >= 60 are kept (younger OASIS-1 participants have no CDR), and only the first
session (MR1) per subject, so each person appears exactly once. The 20 reliability re-scans (MR2) are ignored.

NOTE: OASIS-1 has one visit per person, so it supports AD vs CN only - not sMCI vs pMCI conversion.
"""
from __future__ import annotations

import os as _os
# Limit math-library threads BEFORE numpy/torch load: avoids "OpenBLAS error: Memory allocation still failed"
# on Windows laptops with little free RAM / page file.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import argparse
import glob
import os
import re
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from splits import check_leakage  # noqa: E402

IMG_PATTERN = os.path.join("PROCESSED", "MPRAGE", "T88_111", "*_t88_masked_gfc.img")


def parse_txt(path: str) -> dict:
    out = {}
    with open(path, errors="ignore") as f:
        for line in f:
            m = re.match(r"^\s*([A-Za-z/ ]+?):\s*(.*?)\s*$", line)
            if m:
                out.setdefault(m.group(1).strip().upper(), m.group(2).strip())
    return out


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def collect(root: str) -> pd.DataFrame:
    rows, skipped = [], {"no_image": 0, "no_cdr": 0, "under_60": 0, "not_MR1": 0}
    sessions = sorted(glob.glob(os.path.join(root, "oasis_cross-sectional_disc*", "disc*", "OAS1_*_MR*")))
    sessions += sorted(glob.glob(os.path.join(root, "disc*", "OAS1_*_MR*")))  # discs extracted without wrapper
    for sdir in sessions:
        sid = os.path.basename(sdir)
        if not sid.endswith("_MR1"):
            skipped["not_MR1"] += 1
            continue
        imgs = glob.glob(os.path.join(sdir, IMG_PATTERN))
        txt = os.path.join(sdir, sid + ".txt")
        if not imgs or not os.path.exists(txt):
            skipped["no_image"] += 1
            continue
        meta = parse_txt(txt)
        age, cdr = num(meta.get("AGE")), num(meta.get("CDR"))
        if cdr != cdr:
            skipped["no_cdr"] += 1
            continue
        if age < 60:
            skipped["under_60"] += 1
            continue
        rows.append({
            "ptid": sid.replace("_MR1", ""),
            "session": "ses-M000",
            "label": "CN" if cdr == 0 else "AD",
            "cdr": cdr,
            "age": age,
            "sex": 1.0 if meta.get("M/F", "").lower().startswith("f") else 0.0,
            "education": num(meta.get("EDUC")),   # OASIS-1 codes education 1-5 (not years)
            "apoe4": float("nan"),                # not available in OASIS-1
            "mmse": num(meta.get("MMSE")),        # kept for Table 1 only - NEVER a model input
            "nwbv": num(meta.get("NWBV")),        # normalised whole-brain volume (OASIS) - baseline only
            "etiv": num(meta.get("ETIV")),        # estimated total intracranial volume - baseline only
            "hippo_l": float("nan"),
            "hippo_r": float("nan"),
            "image_path": os.path.abspath(imgs[0]),
        })
    df = pd.DataFrame(rows).drop_duplicates("ptid").reset_index(drop=True)
    print(f"[oasis] found {len(sessions)} session folders -> {len(df)} usable subjects; skipped {skipped}")
    if len(df):
        print(f"[oasis] labels: {df['label'].value_counts().to_dict()}  (CDR: {df['cdr'].value_counts().sort_index().to_dict()})")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oasis-root", default=".", help="folder containing oasis_cross-sectional_disc1, disc2, ...")
    ap.add_argument("--out", default="data_oasis")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    df = collect(a.oasis_root)
    if len(df) < 20 or df["label"].nunique() < 2:
        sys.exit("[oasis] too few subjects or only one class found - check --oasis-root and download more discs")
    os.makedirs(os.path.join(a.out, "labels"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "splits"), exist_ok=True)
    df.to_csv(os.path.join(a.out, "labels", "adcn.tsv"), sep="\t", index=False)

    strat = df["label"] + "_" + df["sex"].astype(int).astype(str)
    if strat.value_counts().min() < 4:
        strat = df["label"]
    trval, test = train_test_split(df, test_size=a.test_frac, random_state=a.seed, stratify=strat)
    strat_tv = strat.loc[trval.index]
    train, val = train_test_split(trval, test_size=a.val_frac / (1 - a.test_frac), random_state=a.seed,
                                  stratify=strat_tv if strat_tv.value_counts().min() >= 2 else trval["label"])
    check_leakage(train, val, test)
    for name, part in [("adcn_train", train), ("adcn_val", val), ("adcn_test", test)]:
        part.to_csv(os.path.join(a.out, "splits", f"{name}.tsv"), sep="\t", index=False)
        print(f"[oasis] {name}: {len(part)} subjects {part['label'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
