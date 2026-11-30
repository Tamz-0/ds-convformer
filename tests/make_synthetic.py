"""
Create a tiny synthetic ADNI-like dataset to smoke-test the whole pipeline (NOT for results).

  python tests/make_synthetic.py --out synthetic --n 60
Produces: synthetic/ADNIMERGE.csv, synthetic/caps/... t1-linear-style NIfTIs, synthetic/volumes.csv,
          synthetic/atlas.nii.gz + atlas_labels.csv
pMCI and AD subjects get simulated hippocampal atrophy so the model has something to learn.
"""
import argparse
import os

import nibabel as nib
import numpy as np
import pandas as pd

SHAPE = (96, 114, 96)
AFF = np.array([[1, 0, 0, -48], [0, 1, 0, -66], [0, 0, 1, -40], [0, 0, 0, 1]], float)
HIPPO = {"left": (-25, -22, -14), "right": (25, -22, -14)}


def vox(xyz):
    return (np.linalg.inv(AFF) @ np.array([*xyz, 1]))[:3]


def brain(rng, atrophy=0.0):
    g = np.indices(SHAPE).astype(np.float32)
    c = np.array(SHAPE)[:, None, None, None] / 2
    r = np.sqrt((((g - c) / (np.array(SHAPE)[:, None, None, None] * 0.42)) ** 2).sum(0))
    img = np.clip(1.2 - r, 0, None) * 800 * (r < 1)
    img += rng.normal(0, 20, SHAPE) * (r < 1)
    vols = []
    for side in ("left", "right"):
        v = vox(HIPPO[side])
        d = np.sqrt(((g - v[:, None, None, None]) ** 2 / np.array([16, 64, 16])[:, None, None, None]).sum(0))
        size = 1.0 - atrophy * (1.2 if side == "left" else 0.8)   # asymmetric atrophy
        img += (d < size) * 400
        vols.append(float((d < size).sum()))
    return np.clip(img, 0, None).astype(np.float32), vols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synthetic")
    ap.add_argument("--n", type=int, default=60, help="subjects per group")
    a = ap.parse_args()
    rng = np.random.RandomState(0)
    rows, vols = [], []
    groups = ["sMCI"] * a.n + ["pMCI"] * (a.n * 2 // 3) + ["CN"] * a.n + ["AD"] * a.n
    for i, grp in enumerate(groups):
        ptid = f"{100 + i // 1000:03d}_S_{i:04d}"
        atrophy = {"CN": 0.0, "sMCI": 0.15, "pMCI": 0.35, "AD": 0.5}[grp] + rng.normal(0, 0.08)
        img, v = brain(rng, max(atrophy, 0))
        sub = "sub-ADNI" + ptid.replace("_", "")
        d = os.path.join(a.out, "caps", "subjects", sub, "ses-M000", "t1_linear")
        os.makedirs(d, exist_ok=True)
        nib.save(nib.Nifti1Image(img, AFF), os.path.join(
            d, f"{sub}_ses-M000_T1w_space-MNI152NLin2009cSym_desc-Crop_res-1x1x1_T1w.nii.gz"))
        vols.append({"ptid": ptid, "hippo_l": v[0], "hippo_r": v[1]})
        base = {"RID": i, "PTID": ptid, "AGE": rng.uniform(60, 85), "PTGENDER": rng.choice(["Male", "Female"]),
                "PTEDUCAT": rng.randint(8, 20), "APOE4": rng.choice([0, 1, 2], p=[.5, .35, .15])}
        if grp == "sMCI":
            visits = [(0, "MCI"), (12, "MCI"), (24, "MCI"), (36, "MCI"), (48, "MCI")]
        elif grp == "pMCI":
            m = int(rng.choice([12, 24, 36]))
            visits = [(0, "MCI")] + [(t, "MCI") for t in (6, 12, 24) if t < m] + [(m, "Dementia"), (m + 12, "Dementia")]
        elif grp == "CN":
            visits = [(0, "CN"), (12, "CN"), (24, "CN")]
        else:
            visits = [(0, "Dementia"), (12, "Dementia")]
        for t, dx in visits:
            rows.append({**base, "VISCODE": "bl" if t == 0 else f"m{t:02d}", "M": t, "DX": dx})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "ADNIMERGE.csv"), index=False)
    pd.DataFrame(vols).to_csv(os.path.join(a.out, "volumes.csv"), index=False)

    # atlas: 1 = left hippocampus, 2 = right hippocampus, 3 = rest of brain
    g = np.indices(SHAPE).astype(np.float32)
    at = np.zeros(SHAPE, np.int16)
    at[brain(np.random.RandomState(1))[0] > 0] = 3
    for k, side in ((1, "left"), (2, "right")):
        v = vox(HIPPO[side])
        d = np.sqrt(((g - v[:, None, None, None]) ** 2 / np.array([16, 64, 16])[:, None, None, None]).sum(0))
        at[d < 1.1] = k
    nib.save(nib.Nifti1Image(at, AFF), os.path.join(a.out, "atlas.nii.gz"))
    pd.DataFrame({"index": [1, 2, 3], "name": ["Hippocampus_L", "Hippocampus_R", "Other"]}).to_csv(
        os.path.join(a.out, "atlas_labels.csv"), index=False)
    print(f"synthetic data for {len(groups)} subjects in {a.out}/")


if __name__ == "__main__":
    main()
