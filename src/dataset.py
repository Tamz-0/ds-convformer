"""
PyTorch dataset for DS-ConvFormer.

For each subject:
  1. load the 1 mm MNI-space T1 (Clinica t1-linear output), reorient to RAS
  2. (train only) random affine + intensity augmentation on the full-resolution volume
  3. crop left / right hippocampal patches at FIXED MNI coordinates (no learned step -> no leakage)
  4. resize the whole brain to img_size^3
  5. z-score intensities inside the brain (non-zero voxels)
  6. clinical vector + auxiliary volume targets normalised with TRAINING-SET statistics only
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

CLINICAL = ["age", "sex", "education", "apoe4"]
AUX = ["hippo_l", "hippo_r"]
LABEL_MAP = {"sMCI": 0, "pMCI": 1, "CN": 0, "AD": 1}

# Approximate hippocampal centres in MNI152 space (mm). Check against your atlas once and adjust.
HIPPO_MNI = {"left": (-25.0, -22.0, -14.0), "right": (25.0, -22.0, -14.0)}


# --------------------------------------------------------------------------- normalisation stats
@dataclass
class NormStats:
    clin_mean: dict = field(default_factory=dict)
    clin_std: dict = field(default_factory=dict)
    aux_mean: dict = field(default_factory=dict)
    aux_std: dict = field(default_factory=dict)

    @classmethod
    def from_train(cls, df: pd.DataFrame) -> "NormStats":
        s = cls()
        for c in CLINICAL:
            v = pd.to_numeric(df.get(c, pd.Series(dtype=float)), errors="coerce")
            if c == "sex":
                s.clin_mean[c], s.clin_std[c] = 0.0, 1.0
            elif v.notna().sum() == 0:          # variable not available in this cohort (e.g. APOE in OASIS-1)
                s.clin_mean[c], s.clin_std[c] = 0.0, 1.0
            else:
                sd = float(v.std()) if v.notna().sum() > 1 else 1.0
                s.clin_mean[c], s.clin_std[c] = float(v.mean()), (sd if sd > 0 else 1.0)
        for c in AUX:
            v = pd.to_numeric(df.get(c, pd.Series(dtype=float)), errors="coerce")
            s.aux_mean[c] = float(v.mean()) if v.notna().any() else 0.0
            sd = float(v.std()) if v.notna().sum() > 1 else 1.0
            s.aux_std[c] = sd if sd > 0 else 1.0
        return s

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.__dict__, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))


# --------------------------------------------------------------------------- volume helpers
def load_ras(path: str, cache_dir: str | None = None):
    """Load a NIfTI reoriented to RAS. Returns (float32 array, affine)."""
    if cache_dir:
        key = hashlib.md5(os.path.abspath(path).encode()).hexdigest()
        npy, aff = os.path.join(cache_dir, key + ".npy"), os.path.join(cache_dir, key + "_aff.npy")
        if os.path.exists(npy):
            return np.load(npy), np.load(aff)
    img = nib.as_closest_canonical(nib.load(path))
    arr = np.asarray(img.dataobj, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[..., 0]
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        np.save(npy, arr)
        np.save(aff, img.affine)
    return arr, img.affine


def mm_to_voxel(affine: np.ndarray, xyz) -> np.ndarray:
    return np.round(np.linalg.inv(affine) @ np.array([*xyz, 1.0]))[:3].astype(int)


def crop_centered(vol: torch.Tensor, center, size: int) -> torch.Tensor:
    """vol: (1, X, Y, Z). Zero-pads when the patch runs past the border."""
    h = size // 2
    pad = [h] * 6
    v = F.pad(vol, pad)
    c = [int(ci) + h for ci in center]
    return v[:, c[0] - h:c[0] - h + size, c[1] - h:c[1] - h + size, c[2] - h:c[2] - h + size]


def zscore_brain(x: torch.Tensor) -> torch.Tensor:
    m = x > 0
    if m.sum() < 10:
        return (x - x.mean()) / (x.std() + 1e-6)
    mu, sd = x[m].mean(), x[m].std() + 1e-6
    out = (x - mu) / sd
    return out * m  # keep background at 0


# --------------------------------------------------------------------------- augmentation
def random_affine(vol: torch.Tensor, rot_deg=10.0, scale=(0.9, 1.1), shift_vox=5, rng=None) -> torch.Tensor:
    """vol (1, X, Y, Z). Small 3D rotation / scaling / translation, trilinear. No left-right flip."""
    rng = rng or np.random
    a = np.deg2rad(rng.uniform(-rot_deg, rot_deg, 3))
    cx, cy, cz = np.cos(a)
    sx, sy, sz = np.sin(a)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    m = rz @ ry @ rx / rng.uniform(*scale)
    dims = np.array(vol.shape[1:], dtype=float)
    t = rng.uniform(-shift_vox, shift_vox, 3) * 2 / dims
    theta = torch.tensor(np.concatenate([m, t[:, None]], 1), dtype=torch.float32)[None]
    # affine_grid works on (N, C, D, H, W); our axes are (X, Y, Z) -> treat as (D, H, W)
    grid = F.affine_grid(theta, (1, 1, *vol.shape[1:]), align_corners=False)
    return F.grid_sample(vol[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]


def random_intensity(x: torch.Tensor, rng=None) -> torch.Tensor:
    rng = rng or np.random
    m = x > 0
    if rng.rand() < 0.5:  # gamma
        lo, hi = x[m].min(), x[m].max()
        x = torch.where(m, ((x - lo) / (hi - lo + 1e-6)).clamp(0, 1) ** rng.uniform(0.8, 1.2) * (hi - lo) + lo, x)
    if rng.rand() < 0.3:  # smooth multiplicative bias field
        coarse = torch.from_numpy(rng.uniform(0.9, 1.1, (1, 1, 4, 4, 4)).astype(np.float32))
        field_ = F.interpolate(coarse, size=x.shape[1:], mode="trilinear", align_corners=False)[0]
        x = x * field_
    if rng.rand() < 0.5:  # gaussian noise
        sd = x[m].std() if m.any() else x.std()
        x = x + torch.randn_like(x) * sd * rng.uniform(0.01, 0.03) * m
    return x


# --------------------------------------------------------------------------- dataset
class MRIDataset(Dataset):
    def __init__(self, df: pd.DataFrame, stats: NormStats, img_size=128, patch_size=48,
                 train=False, cache_dir=None, hippo_mni=HIPPO_MNI, seed=0, hippo_voxel=None):
        """hippo_voxel: optional {"left": [i, j, k], "right": [i, j, k]} voxel centres in the RAS-reoriented
        image grid. Use it when all images share one atlas grid (e.g. OASIS T88_111); it overrides hippo_mni."""
        self.df = df.reset_index(drop=True)
        self.stats, self.img_size, self.patch_size = stats, img_size, patch_size
        self.train, self.cache_dir, self.hippo_mni = train, cache_dir, hippo_mni
        self.hippo_voxel = hippo_voxel
        self.rng = np.random.RandomState(seed)

    def hippo_centers(self, affine):
        if self.hippo_voxel:
            return {k: np.array(self.hippo_voxel[k], dtype=int) for k in ("left", "right")}
        return {k: mm_to_voxel(affine, self.hippo_mni[k]) for k in ("left", "right")}

    def __len__(self):
        return len(self.df)

    def _clinical(self, r) -> torch.Tensor:
        v = []
        for c in CLINICAL:
            x = pd.to_numeric(r.get(c), errors="coerce")
            x = self.stats.clin_mean[c] if pd.isna(x) else x
            v.append((x - self.stats.clin_mean[c]) / (self.stats.clin_std[c] or 1.0))
        return torch.tensor(v, dtype=torch.float32)

    def _aux(self, r):
        vals, mask = [], []
        for c in AUX:
            x = pd.to_numeric(r.get(c), errors="coerce")
            if pd.isna(x):
                vals.append(0.0)
                mask.append(0.0)
            else:
                vals.append((x - self.stats.aux_mean[c]) / (self.stats.aux_std[c] or 1.0))
                mask.append(1.0)
        return torch.tensor(vals, dtype=torch.float32), torch.tensor(mask, dtype=torch.float32)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        arr, aff = load_ras(r["image_path"], self.cache_dir)
        vol = torch.from_numpy(arr)[None]  # (1, X, Y, Z) at 1 mm
        if self.train:
            vol = random_affine(vol, rng=self.rng)
            vol = random_intensity(vol, rng=self.rng)
        c = self.hippo_centers(aff)
        left = crop_centered(vol, c["left"], self.patch_size)
        right = crop_centered(vol, c["right"], self.patch_size)
        image = F.interpolate(vol[None], size=(self.img_size,) * 3, mode="trilinear", align_corners=False)[0]
        aux, aux_mask = self._aux(r)
        return {
            "image": zscore_brain(image),
            "left": zscore_brain(left),
            "right": zscore_brain(right),
            "clinical": self._clinical(r),
            "label": torch.tensor(float(LABEL_MAP[r["label"]])),
            "aux": aux,
            "aux_mask": aux_mask,
            "ptid": str(r["ptid"]),
        }
