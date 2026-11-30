"""
Quantitative explainability for DS-ConvFormer.

  python src/explain.py --checkpoint runs/mci_fold0_seed0/best.pt --data data/splits/mci_test.tsv \
      --atlas atlas/AAL3_MNI.nii.gz --atlas-labels atlas/AAL3_labels.csv --out results/explain

Outputs
  * mean Grad-CAM maps (global stream, and hippocampal stream pasted back into brain space) as NIfTI,
    averaged over correctly classified pMCI and sMCI subjects -> overlay in FSLeyes / nilearn
  * region_attention.csv : share of total Grad-CAM attention per atlas region, per subject
  * top_regions.csv      : regions ranked by mean attention (correct pMCI)
  * summary.json         : Spearman rho between hippocampal attention and hippocampal volume,
                           randomisation sanity check (Adebayo et al., 2018), mean global/local gate
Atlas labels CSV: columns  index, name   (index = integer value in the atlas NIfTI).
"""
from __future__ import annotations

import os as _os
# Limit math-library threads BEFORE numpy/torch load: avoids "OpenBLAS error: Memory allocation still failed"
# on Windows laptops with little free RAM / page file.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import argparse
import json
import os
import sys

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy import stats as sps

sys.path.insert(0, os.path.dirname(__file__))
from dataset import HIPPO_MNI, MRIDataset, NormStats, load_ras, mm_to_voxel  # noqa: E402
from model import DSConvFormer, ModelConfig  # noqa: E402


def gradcam(model, b, dev):
    """Returns global CAM (img grid) and left/right local CAMs (patch grid), plus prob and gate."""
    model.store_features = True
    model.zero_grad(set_to_none=True)
    x = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
    out = model(x["image"], x["left"], x["right"], x["clinical"])
    feats = {k: v for k, v in model._feat.items()}
    for v in feats.values():
        v.retain_grad()
    out["logit"].sum().backward()
    cams = {}
    for k, f in feats.items():
        w = f.grad.mean(dim=(2, 3, 4), keepdim=True)
        cam = F.relu((w * f).sum(1, keepdim=True)).detach()
        cams[k] = cam
    res = {"prob": torch.sigmoid(out["logit"]).detach().cpu().numpy(),
           "gate": None if out["gate"] is None else out["gate"].detach().cpu().numpy()}
    bsz = x["image"].shape[0] if x["image"] is not None else x["left"].shape[0]
    if "global" in cams:
        res["global"] = F.interpolate(cams["global"], size=x["image"].shape[2:], mode="trilinear",
                                      align_corners=False)[:, 0].cpu().numpy()
    if "local" in cams:
        loc = F.interpolate(cams["local"], size=x["left"].shape[2:], mode="trilinear", align_corners=False)[:, 0]
        res["left"] = loc[:bsz].cpu().numpy()
        res["right"] = torch.flip(loc[bsz:], dims=[1]).cpu().numpy()  # undo the mirroring
    model.store_features = False
    return res


def to_brain_space(cam_img, shape):
    """Resize a CAM on the img_size grid back to the original 1 mm volume grid."""
    zoom = [s / c for s, c in zip(shape, cam_img.shape)]
    return ndimage.zoom(cam_img, zoom, order=1)


def paste_patch(shape, patch, center):
    out = np.zeros(shape, dtype=np.float32)
    h = patch.shape[0] // 2
    sl_out, sl_in = [], []
    for c, n, ps in zip(center, shape, patch.shape):
        lo, hi = int(c) - h, int(c) - h + ps
        sl_out.append(slice(max(lo, 0), min(hi, n)))
        sl_in.append(slice(max(lo, 0) - lo, ps - (hi - min(hi, n))))
    out[tuple(sl_out)] = patch[tuple(sl_in)]
    return out


def resample_atlas(atlas_path, target_affine, target_shape):
    """Nearest-neighbour resampling of the atlas onto the image grid (both in MNI space)."""
    at = nib.as_closest_canonical(nib.load(atlas_path))
    data = np.asarray(at.dataobj).astype(np.int32)
    vox2vox = np.linalg.inv(at.affine) @ target_affine
    grid = np.indices(target_shape).reshape(3, -1)
    coords = vox2vox[:3, :3] @ grid + vox2vox[:3, 3:4]
    return ndimage.map_coordinates(data, coords, order=0, mode="constant").reshape(target_shape)


def region_shares(cam, atlas, labels):
    total = cam.sum() + 1e-8
    return {name: float(cam[atlas == idx].sum() / total) for idx, name in labels.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True, help="TSV of subjects to explain (usually the test set)")
    ap.add_argument("--atlas", required=True, help="atlas NIfTI in the same MNI space as the images")
    ap.add_argument("--atlas-labels", required=True, help="CSV with columns index,name")
    ap.add_argument("--hippo-regions", default="Hippocampus", help="substring identifying hippocampus labels")
    ap.add_argument("--max-subjects", type=int, default=None)
    ap.add_argument("--config", default=None, help="config with data.hippo_voxel (needed for OASIS)")
    ap.add_argument("--out", default="results/explain")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    ck = torch.load(a.checkpoint, map_location="cpu")
    mc = ModelConfig(**ck["model_cfg"])
    model = DSConvFormer(mc)
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    rand_model = DSConvFormer(mc).to(dev).eval()          # randomised weights for the sanity check
    stats = NormStats.load(os.path.join(os.path.dirname(a.checkpoint), "norm_stats.json"))

    df = pd.read_csv(a.data, sep="\t")
    if a.max_subjects:
        df = df.head(a.max_subjects)
    hv = None
    if a.config:
        import yaml
        hv = (yaml.safe_load(open(a.config)).get("data") or {}).get("hippo_voxel")
    ds = MRIDataset(df, stats, mc.img_size, mc.patch_size, train=False, hippo_voxel=hv)
    lab_df = pd.read_csv(a.atlas_labels)
    labels = dict(zip(lab_df["index"].astype(int), lab_df["name"].astype(str)))
    hippo_names = [n for n in labels.values() if a.hippo_regions.lower() in n.lower()]

    rows, sums, counts, sanity, gates = [], {}, {}, [], []
    atlas, ref_aff, ref_shape = None, None, None
    for i in range(len(ds)):
        item = ds[i]
        b = {k: (v[None] if torch.is_tensor(v) else [v]) for k, v in item.items()}
        res = gradcam(model, b, dev)
        arr, aff = load_ras(df.iloc[i]["image_path"])
        if atlas is None:
            atlas, ref_aff, ref_shape = resample_atlas(a.atlas, aff, arr.shape), aff, arr.shape
        cam = np.zeros(arr.shape, np.float32)
        if "global" in res:
            g = to_brain_space(res["global"][0], arr.shape)
            cam += g / (g.max() + 1e-8)
        if "left" in res:
            centers = ds.hippo_centers(aff)
            for side in ("left", "right"):
                p = paste_patch(arr.shape, res[side][0], centers[side])
                cam += p / (p.max() + 1e-8)
        y, prob = int(item["label"].item()), float(res["prob"][0])
        correct = (prob >= 0.5) == bool(y)
        shares = region_shares(cam, atlas, labels)
        rows.append({"ptid": item["ptid"], "label": y, "prob": prob, "correct": correct,
                     "hippo_share": sum(shares[n] for n in hippo_names),
                     "hippo_vol": np.nansum([df.iloc[i].get("hippo_l", np.nan), df.iloc[i].get("hippo_r", np.nan)]),
                     **shares})
        key = f"{'pMCI' if y else 'sMCI'}_{'correct' if correct else 'wrong'}"
        sums[key] = sums.get(key, 0) + cam
        counts[key] = counts.get(key, 0) + 1
        if res["gate"] is not None:
            gates.append(res["gate"][0])
        # randomisation sanity check: CAM of an untrained network should NOT resemble the trained one
        rres = gradcam(rand_model, b, dev)
        if "global" in rres and "global" in res:
            a_, b_ = res["global"][0].ravel(), rres["global"][0].ravel()
            # a flat map from the random network is maximally unlike the trained map -> rho = 0
            sanity.append(0.0 if a_.std() == 0 or b_.std() == 0 else sps.spearmanr(a_, b_)[0])

    reg = pd.DataFrame(rows)
    reg.to_csv(os.path.join(a.out, "region_attention.csv"), index=False)
    region_cols = list(labels.values())
    sel = reg[(reg["label"] == 1) & reg["correct"]]
    sel = sel if len(sel) else reg
    top = sel[region_cols].mean().sort_values(ascending=False).head(15)
    top.rename("mean_attention_share").to_csv(os.path.join(a.out, "top_regions.csv"))
    for key, s in sums.items():
        nib.save(nib.Nifti1Image((s / counts[key]).astype(np.float32), ref_aff),
                 os.path.join(a.out, f"mean_gradcam_{key}.nii.gz"))

    summary = {"n_subjects": len(reg), "top_regions_correct_pMCI": top.round(4).to_dict()}
    vol_ok = reg["hippo_vol"].replace(0, np.nan).notna()
    if vol_ok.sum() > 5:
        rho, p = sps.spearmanr(reg.loc[vol_ok, "hippo_share"], reg.loc[vol_ok, "hippo_vol"])
        summary["spearman_hippo_attention_vs_volume"] = {"rho": float(rho), "p": float(p)}
    if sanity:
        summary["randomisation_check_mean_spearman"] = float(np.nanmean(sanity))
        summary["randomisation_check_note"] = "values near 0 mean the explanations depend on the learned weights (good)"
    if gates:
        g = np.array(gates)
        summary["mean_gate"] = {"global": float(g[:, 0].mean()), "local": float(g[:, 1].mean())}
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
