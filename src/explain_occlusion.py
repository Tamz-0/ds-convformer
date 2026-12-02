"""
Occlusion-sensitivity maps for the OASIS-1 AD/CN ensemble (finer and model-agnostic, unlike Grad-CAM,
whose last 3D feature map is only 3x3x3 for a 96^3 input).

For each test subject and each fold model, a cube of the 1 mm brain volume is blanked (set to background)
at every position of a regular grid; the FULL model is re-run (global image AND hippocampal patches are
re-derived from the occluded volume, exactly as in training-time preprocessing), and the change in the AD
logit is recorded:

    evidence(region) = logit(original) - logit(region blanked)
      > 0  the region pushed the prediction towards AD
      < 0  the region pushed the prediction towards CN

Outputs (results_oasis_v3/occlusion/):
  occlusion_figure.png   mean evidence map for correctly classified AD and CN subjects, and AD - CN
  mean_occlusion_*.nii.gz
  region_ranking.csv     grid cells ranked by mean |evidence| (with the cell centre in voxel coordinates)
  summary.json           share of total |evidence| inside the hippocampal boxes vs. their volume share

  python src/explain_occlusion.py --checkpoints "runs_oasis_v3/adcn_cv*_seed0/best.pt" \
      --data data_oasis/splits/adcn_test.tsv --config configs/oasis_v3.yaml --out results_oasis_v3/occlusion
Runtime on an RTX 3050: roughly 30-60 min for 40 subjects x 5 models (392 positions each). Do not run
while training (both need the GPU); run it between two ablations.
"""
from __future__ import annotations

import os as _os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import argparse
import glob
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from dataset import CLINICAL, NormStats, crop_centered, load_ras, zscore_brain  # noqa: E402
from model import DSConvFormer, ModelConfig  # noqa: E402


def clinical_vec(row, stats):
    v = []
    for c in CLINICAL:
        x = pd.to_numeric(row.get(c), errors="coerce")
        x = stats.clin_mean[c] if pd.isna(x) else x
        v.append((x - stats.clin_mean[c]) / (stats.clin_std[c] or 1.0))
    return torch.tensor(v, dtype=torch.float32)


@torch.no_grad()
def batch_logits(model, vols, centers, img_size, patch, clin, amp):
    """vols: (B, 1, X, Y, Z) on GPU -> logits (B,), same preprocessing as MRIDataset (train=False)."""
    imgs, lefts, rights = [], [], []
    for v in vols:
        lefts.append(zscore_brain(crop_centered(v, centers["left"], patch)))
        rights.append(zscore_brain(crop_centered(v, centers["right"], patch)))
        imgs.append(zscore_brain(F.interpolate(v[None], size=(img_size,) * 3, mode="trilinear",
                                               align_corners=False)[0]))
    with torch.autocast(device_type=vols.device.type, enabled=amp):
        out = model(torch.stack(imgs), torch.stack(lefts), torch.stack(rights),
                    clin[None].expand(len(vols), -1).to(vols.device))
    return out["logit"].float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--cube", type=int, default=24, help="occluder edge length in mm (voxels)")
    ap.add_argument("--stride", type=int, default=24, help="grid step in mm (voxels)")
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--threshold", type=float, default=0.5, help="probability threshold for 'correct'")
    ap.add_argument("--out", default="results_oasis_v3/occlusion")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    os.makedirs(a.out, exist_ok=True)
    cfg = yaml.safe_load(open(a.config))
    hv = (cfg.get("data") or {}).get("hippo_voxel")
    assert hv, "config needs data.hippo_voxel"
    centers = {k: np.array(hv[k], dtype=int) for k in ("left", "right")}
    cache = cfg.get("cache_dir")
    paths = sorted(glob.glob(a.checkpoints))
    assert paths, f"no checkpoints match {a.checkpoints}"
    models = []
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        mc = ModelConfig(**ck["model_cfg"])
        m = DSConvFormer(mc)
        m.load_state_dict(ck["model"])
        models.append((m.to(dev).eval(), mc, NormStats.load(os.path.join(os.path.dirname(p), "norm_stats.json"))))
    df = pd.read_csv(a.data, sep="\t")

    arr0, aff = load_ras(df.iloc[0]["image_path"], cache)
    shape = arr0.shape
    starts = [list(range(0, n - a.cube + 1, a.stride)) or [0] for n in shape]
    grid = [(x, y, z) for x in starts[0] for y in starts[1] for z in starts[2]]
    print(f"[occlusion] {len(paths)} models x {len(df)} subjects x {len(grid)} positions "
          f"(cube {a.cube} mm, stride {a.stride} mm) on {dev}")

    sums, counts, rows = {}, {}, []
    brain_sum = np.zeros(shape, np.float64)
    cell_ev = np.zeros((len(df), len(grid)), np.float32)
    t0 = time.time()
    for i in range(len(df)):
        r = df.iloc[i]
        arr, _ = load_ras(r["image_path"], cache)
        brain_sum += arr
        vol = torch.from_numpy(arr)[None].to(dev)                      # (1, X, Y, Z)
        ev_sum = np.zeros(len(grid), np.float64)
        probs = []
        for m, mc, st in models:
            clin = clinical_vec(r, st)
            base = batch_logits(m, vol[None], centers, mc.img_size, mc.patch_size, clin, amp)[0].item()
            probs.append(1 / (1 + np.exp(-base)))
            ev = []
            for j in range(0, len(grid), a.batch):
                chunk = grid[j:j + a.batch]
                vs = vol[None].repeat(len(chunk), 1, 1, 1, 1)
                for k, (x, y, z) in enumerate(chunk):
                    vs[k, :, x:x + a.cube, y:y + a.cube, z:z + a.cube] = 0
                ev.append(base - batch_logits(m, vs, centers, mc.img_size, mc.patch_size, clin, amp).cpu().numpy())
            ev_sum += np.concatenate(ev)
        ev_mean = ev_sum / len(models)
        cell_ev[i] = ev_mean
        emap = np.zeros(shape, np.float32)
        for (x, y, z), e in zip(grid, ev_mean):
            emap[x:x + a.cube, y:y + a.cube, z:z + a.cube] = e
        emap *= arr > 0
        y_true = int(r["label"] in ("AD", "pMCI"))
        prob = float(np.mean(probs))
        correct = (prob >= a.threshold) == bool(y_true)
        key = f"{'AD' if y_true else 'CN'}_{'correct' if correct else 'wrong'}"
        sums[key] = sums.get(key, 0) + emap
        counts[key] = counts.get(key, 0) + 1
        rows.append({"ptid": r["ptid"], "label": "AD" if y_true else "CN", "prob": prob, "correct": correct})
        el = time.time() - t0
        print(f"  {i + 1}/{len(df)} {r['ptid']} {'AD' if y_true else 'CN'} p={prob:.2f}  "
              f"[{el / 60:.1f} min, ~{el / (i + 1) * (len(df) - i - 1) / 60:.0f} min left]", flush=True)

    maps = {k: (s / counts[k]).astype(np.float32) for k, s in sums.items()}
    for k, mp in maps.items():
        nib.save(nib.Nifti1Image(mp, aff), os.path.join(a.out, f"mean_occlusion_{k}.nii.gz"))
    mean_brain = (brain_sum / len(df)).astype(np.float32)

    # hippocampal share of |evidence| vs volume share (all subjects)
    brain = mean_brain > 0
    ps = models[0][1].patch_size
    hip = np.zeros(shape, bool)
    for c in centers.values():
        sl = tuple(slice(max(int(ci) - ps // 2, 0), min(int(ci) - ps // 2 + ps, n)) for ci, n in zip(c, shape))
        hip[sl] = True
    allmap = np.abs(sum(sums.values()) / len(df)) * brain
    hip_share = float(allmap[hip].sum() / (allmap.sum() + 1e-8))
    vol_share = float((hip & brain).sum() / brain.sum())

    # ranking of grid cells by mean |evidence|
    rank = pd.DataFrame({"cell_centre_vox": [f"({x + a.cube // 2},{y + a.cube // 2},{z + a.cube // 2})" for x, y, z in grid],
                         "mean_evidence_AD_subjects": cell_ev[[r["label"] == "AD" for r in rows]].mean(0),
                         "mean_evidence_CN_subjects": cell_ev[[r["label"] == "CN" for r in rows]].mean(0),
                         "mean_abs_evidence": np.abs(cell_ev).mean(0),
                         "overlaps_hippocampal_box": [bool(hip[x:x + a.cube, y:y + a.cube, z:z + a.cube].any())
                                                      for x, y, z in grid]})
    rank = rank.sort_values("mean_abs_evidence", ascending=False)
    rank.to_csv(os.path.join(a.out, "region_ranking.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "subjects.csv"), index=False)

    # figure: rows = AD correct, CN correct, AD - CN; columns = axial / coronal / sagittal through left hippocampus
    x, y, z = [int(c) for c in centers["left"]]
    keys = [k for k in ("AD_correct", "CN_correct") if k in maps]
    show = [(k, maps[k]) for k in keys]
    if len(keys) == 2:
        show.append(("AD minus CN", maps["AD_correct"] - maps["CN_correct"]))
    vmax = max(np.abs(mp).max() for _, mp in show) or 1.0
    fig, ax = plt.subplots(len(show), 3, figsize=(10, 3.3 * len(show)))
    ax = np.atleast_2d(ax)
    for rr, (name, mp) in enumerate(show):
        for cc, (bg, ov, ttl) in enumerate([(mean_brain[:, :, z].T, mp[:, :, z].T, "axial"),
                                             (mean_brain[:, y, :].T, mp[:, y, :].T, "coronal"),
                                             (mean_brain[x, :, :].T, mp[x, :, :].T, "sagittal")]):
            axx = ax[rr, cc]
            axx.imshow(bg, cmap="gray", origin="lower")
            im = axx.imshow(np.ma.masked_where(np.abs(ov) < 0.25 * vmax, ov), cmap="RdBu_r",
                            vmin=-vmax, vmax=vmax, alpha=0.65, origin="lower")
            axx.set_xticks([]); axx.set_yticks([])
            if rr == 0:
                axx.set_title(ttl)
            if cc == 0:
                axx.set_ylabel(name.replace("_", " "))
    fig.colorbar(im, ax=ax.ravel().tolist(), shrink=0.6,
                 label="change in AD logit when region is removed\n(red = evidence for AD, blue = evidence for CN)")
    fig.savefig(os.path.join(a.out, "occlusion_figure.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    summary = {"n_subjects": len(df), "n_models": len(paths), "cube_mm": a.cube, "stride_mm": a.stride,
               "n_positions": len(grid), "groups": counts,
               "hippocampal_share_of_abs_evidence": hip_share, "hippocampal_share_of_brain_volume": vol_share,
               "hippocampal_enrichment": hip_share / vol_share,
               "top10_cells": rank.head(10).round(4).to_dict("records"),
               "minutes": round((time.time() - t0) / 60, 1)}
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(json.dumps({k: v for k, v in summary.items() if k != "top10_cells"}, indent=2, default=str))
    print(rank.head(10).to_string(index=False))
    print(f"[occlusion] wrote {a.out}/occlusion_figure.png, summary.json, region_ranking.csv, mean_occlusion_*.nii.gz")


if __name__ == "__main__":
    main()
