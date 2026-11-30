"""
Build sMCI / pMCI (and AD / CN) labels from ADNIMERGE.csv.

Definitions (same as Wen et al. 2020 / ClinicaDL):
  pMCI : MCI at baseline, AD ("Dementia") at a visit within `horizon` months,
         and never reverts to MCI/CN after the first AD diagnosis.
  sMCI : MCI at baseline, MCI at every visit, last MCI visit >= `horizon` months.
  Excluded: reverters (MCI -> CN), too-short follow-up, late converters (optional).

Usage:
  python src/labels.py --adnimerge ADNIMERGE.csv --caps /data/caps --out data/labels
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

CLINICAL = ["age", "sex", "education", "apoe4"]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["M"] = pd.to_numeric(df["M"], errors="coerce")
    df = df.dropna(subset=["M"])
    df["DX"] = df["DX"].replace({"Dementia": "AD"})
    return df.sort_values(["PTID", "M"])


def _baseline_row(g: pd.DataFrame) -> pd.Series:
    bl = g[g["VISCODE"].astype(str).str.lower().isin(["bl", "m0", "m00"])]
    return (bl if len(bl) else g).iloc[0]


def build_mci_labels(df: pd.DataFrame, horizon: int = 36, keep_late_converters: bool = False) -> pd.DataFrame:
    rows, reasons = [], {}
    for ptid, g in _clean(df).groupby("PTID"):
        g = g.dropna(subset=["DX"])
        if g.empty:
            continue
        bl = _baseline_row(g)
        if bl["DX"] != "MCI" or bl["M"] != 0:
            continue
        dx, months = g["DX"].tolist(), g["M"].tolist()
        if "CN" in dx:
            reasons["reverts_to_CN"] = reasons.get("reverts_to_CN", 0) + 1
            continue
        if "AD" in dx:
            first_ad = dx.index("AD")
            if any(d != "AD" for d in dx[first_ad:]):
                reasons["unstable_after_AD"] = reasons.get("unstable_after_AD", 0) + 1
                continue
            conv_month = months[first_ad]
            if conv_month <= horizon:
                label, t = "pMCI", conv_month
            elif keep_late_converters:
                label, t = "sMCI", conv_month
            else:
                reasons["late_converter"] = reasons.get("late_converter", 0) + 1
                continue
        else:
            last = max(months)
            if last < horizon:
                reasons["short_followup"] = reasons.get("short_followup", 0) + 1
                continue
            label, t = "sMCI", last
        rows.append(_row(bl, label, t))
    out = pd.DataFrame(rows)
    print(f"[labels] MCI cohort: {out['label'].value_counts().to_dict() if len(out) else {}}  excluded: {reasons}")
    return out


def build_adcn_labels(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ptid, g in _clean(df).groupby("PTID"):
        g = g.dropna(subset=["DX"])
        if g.empty:
            continue
        bl = _baseline_row(g)
        if bl["M"] != 0:
            continue
        if bl["DX"] == "AD":
            rows.append(_row(bl, "AD", 0))
        elif bl["DX"] == "CN" and not g["DX"].isin(["MCI", "AD"]).any():
            rows.append(_row(bl, "CN", g["M"].max()))   # stable CN only
    out = pd.DataFrame(rows)
    print(f"[labels] AD/CN cohort: {out['label'].value_counts().to_dict() if len(out) else {}}")
    return out


def _row(bl: pd.Series, label: str, t: float) -> dict:
    return {
        "ptid": bl["PTID"],
        "rid": bl.get("RID"),
        "session": "ses-M000",
        "label": label,
        "months": t,
        "age": bl.get("AGE"),
        "sex": 1.0 if str(bl.get("PTGENDER")).lower().startswith("f") else 0.0,
        "education": bl.get("PTEDUCAT"),
        "apoe4": bl.get("APOE4"),
    }


def attach_images(lab: pd.DataFrame, caps: str | None, pattern: str | None = None) -> pd.DataFrame:
    """Find the Clinica t1-linear image of each subject's baseline session.

    Default pattern follows Clinica CAPS: caps/subjects/sub-ADNI{PTID}/ses-M000/t1_linear/*T1w.nii.gz
    (PTID with '_' removed). Older Clinica versions use ses-M00 - both are tried.
    """
    if caps is None:
        lab["image_path"] = np.nan
        return lab
    paths = []
    for ptid in lab["ptid"]:
        sub = "sub-ADNI" + str(ptid).replace("_", "")
        found = None
        for ses in ("ses-M000", "ses-M00"):
            pat = pattern or os.path.join(caps, "subjects", sub, ses, "t1_linear", "*T1w.nii.gz")
            hits = sorted(glob.glob(pat.format(sub=sub, ses=ses)))
            hits = [h for h in hits if "desc-Crop" in h] or hits
            if hits:
                found = hits[0]
                break
        paths.append(found)
    lab["image_path"] = paths
    missing = lab["image_path"].isna().sum()
    if missing:
        print(f"[labels] {missing} subjects have no preprocessed image - dropped")
    return lab.dropna(subset=["image_path"]).reset_index(drop=True)


def attach_volumes(lab: pd.DataFrame, volumes_csv: str | None) -> pd.DataFrame:
    """Optional FastSurfer volumes: CSV with columns ptid, hippo_l, hippo_r (mm^3)."""
    if volumes_csv is None:
        lab["hippo_l"], lab["hippo_r"] = np.nan, np.nan
        return lab
    v = pd.read_csv(volumes_csv)[["ptid", "hippo_l", "hippo_r"]]
    return lab.merge(v, on="ptid", how="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adnimerge", required=True)
    ap.add_argument("--caps", default=None, help="Clinica CAPS directory with t1-linear outputs")
    ap.add_argument("--volumes", default=None, help="CSV: ptid, hippo_l, hippo_r")
    ap.add_argument("--horizon", type=int, default=36)
    ap.add_argument("--keep-late-converters", action="store_true")
    ap.add_argument("--out", default="data/labels")
    a = ap.parse_args()

    df = pd.read_csv(a.adnimerge, low_memory=False)
    os.makedirs(a.out, exist_ok=True)
    mci = attach_volumes(attach_images(build_mci_labels(df, a.horizon, a.keep_late_converters), a.caps), a.volumes)
    adcn = attach_volumes(attach_images(build_adcn_labels(df), a.caps), a.volumes)
    mci.to_csv(os.path.join(a.out, "mci.tsv"), sep="\t", index=False)
    adcn.to_csv(os.path.join(a.out, "adcn.tsv"), sep="\t", index=False)
    print(f"[labels] wrote {len(mci)} MCI and {len(adcn)} AD/CN subjects to {a.out}")


if __name__ == "__main__":
    main()
