"""
Grad-CAM explainability for the OASIS-1 AD/CN ensemble (no external atlas needed).

OASIS T88_111 images are in Talairach (1988) atlas space, not MNI, so the MNI atlas route in explain.py
does not apply. This script instead reports, for the GLOBAL (whole-brain) stream only:

  * hippocampal enrichment: share of Grad-CAM attention that falls inside the two hippocampal boxes,
    divided by the share of brain volume those boxes occupy (1.0 = no preference; >1 = the whole-brain
    stream concentrates on the hippocampal regions even though nobody told it where they are)
  * mean Grad-CAM maps for correctly classified AD and CN subjects (NIfTI + a PNG figure)
  * randomisation sanity check (Adebayo et al., 2018): Spearman rho between maps of the trained and a
    randomly initialised network; values near 0 mean the maps depend on what was learned
  * mean global/local gate of the fusion module (how much each stream is used)

Maps are averaged over all checkpoints given (the 5 fold models) for every subject.

  python src/explain_oasis.py --checkpoints "runs_oasis_v3/adcn_cv*_seed0/best.pt" \
      --data data_oasis/splits/adcn_test.tsv --config configs/oasis_v3.yaml --out results_oasis_v3/explain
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from scipy import stats as sps  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from dataset import MRIDataset, NormStats, load_ras  # noqa: E402
from explain import gradcam, to_brain_space  # noqa: E402
from model import DSConvFormer, ModelConfig  # noqa: E402


def box_mask(shape, center, size):
    m = np.zeros(shape, bool)
    h = size // 2
    sl = tuple(slice(max(int(c) - h, 0), min(int(c) - h + size, n)) for c, n in zip(center, shape))
    m[sl] = True
    return m


def load_models(paths, dev):
    out = []
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        mc = ModelConfig(**ck["model_cfg"])
        m = DSConvFormer(mc)
        m.load_state_dict(ck["model"])
        out.append((m.to(dev).eval(), mc, NormStats.load(os.path.join(os.path.dirname(p), "norm_stats.json"))))
    return out


def figure(mean_brain, maps, center, out_png):
    """Rows: correct AD, correct CN, AD minus CN. Columns: axial / coronal / sagittal through the left hippocampus."""
    x, y, z = [int(c) for c in center]
    keys = [k for k in ("AD_correct", "CN_correct") if k in maps]
    rows = keys + (["AD_minus_CN"] if len(keys) == 2 else [])
    fig, ax = plt.subplots(len(rows), 3, figsize=(10, 3.2 * len(rows)))
    ax = np.atleast_2d(ax)
    for r, key in enumerate(rows):
        m = maps["AD_correct"] - maps["CN_correct"] if key == "AD_minus_CN" else maps[key]
        cmap, vmin = ("RdBu_r", -np.abs(m).max()) if key == "AD_minus_CN" else ("hot", 0)
        vmax = np.abs(m).max() if key == "AD_minus_CN" else m.max()
        for c, (bg, ov, title) in enumerate([
                (mean_brain[:, :, z].T, m[:, :, z].T, "axial"),
                (mean_brain[:, y, :].T, m[:, y, :].T, "coronal"),
                (mean_brain[x, :, :].T, m[x, :, :].T, "sagittal")]):
            a = ax[r, c]
            a.imshow(bg, cmap="gray", origin="lower")
            a.imshow(np.ma.masked_where(np.abs(ov) < 0.15 * vmax, ov), cmap=cmap, vmin=vmin, vmax=vmax,
                     alpha=0.6, origin="lower")
            a.set_xticks([]); a.set_yticks([])
            if r == 0:
                a.set_title(title)
            if c == 0:
                a.set_ylabel(key.replace("_", " "))
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", required=True, help='glob, e.g. "runs_oasis_v3/adcn_cv*_seed0/best.pt"')
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", required=True, help="config with data.hippo_voxel and cache_dir")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="probability threshold for 'correct' (use the evaluate.py threshold for consistency)")
    ap.add_argument("--out", default="results_oasis_v3/explain")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    cfg = yaml.safe_load(open(a.config))
    hv = (cfg.get("data") or {}).get("hippo_voxel")
    cache = cfg.get("cache_dir")
    paths = sorted(glob.glob(a.checkpoints))
    assert paths, f"no checkpoints match {a.checkpoints}"
    models = load_models(paths, dev)
    rand = [DSConvFormer(mc).to(dev).eval() for _, mc, _ in models]
    df = pd.read_csv(a.data, sep="\t")
    print(f"[explain] {len(paths)} models x {len(df)} subjects on {dev}")

    rows, sums, counts, sanity, gates = [], {}, {}, [], []
    brain_sum, ref_aff, hippo, center_l = None, None, None, None
    for i in range(len(df)):
        arr, aff = load_ras(df.iloc[i]["image_path"], cache)
        if hippo is None:
            ref_aff = aff
            ds0 = MRIDataset(df.iloc[[i]], models[0][2], models[0][1].img_size, models[0][1].patch_size,
                             train=False, cache_dir=cache, hippo_voxel=hv)
            cen = ds0.hippo_centers(aff)
            center_l = cen["left"]
            ps = models[0][1].patch_size
            hippo = box_mask(arr.shape, cen["left"], ps) | box_mask(arr.shape, cen["right"], ps)
            brain_sum = np.zeros(arr.shape, np.float64)
        brain_sum += arr
        cams, probs = [], []
        for (m, mc, st), rm in zip(models, rand):
            ds = MRIDataset(df.iloc[[i]], st, mc.img_size, mc.patch_size, train=False, cache_dir=cache, hippo_voxel=hv)
            item = ds[0]
            b = {k: (v[None] if torch.is_tensor(v) else [v]) for k, v in item.items()}
            res = gradcam(m, b, dev)
            probs.append(float(res["prob"][0]))
            if res["gate"] is not None:
                gates.append(res["gate"][0])
            if "global" in res:
                g = to_brain_space(res["global"][0], arr.shape)
                cams.append(g / (g.max() + 1e-8))
                rres = gradcam(rm, b, dev)
                a_, b_ = res["global"][0].ravel(), rres["global"][0].ravel()
                sanity.append(0.0 if a_.std() == 0 or b_.std() == 0 else sps.spearmanr(a_, b_)[0])
        cam = np.mean(cams, 0) * (arr > 0)          # restrict to brain (images are skull-stripped)
        y = int(df.iloc[i]["label"] in ("AD", "pMCI"))
        prob = float(np.mean(probs))
        correct = (prob >= a.threshold) == bool(y)
        brain = arr > 0
        share = float(cam[hippo].sum() / (cam.sum() + 1e-8))
        vol_share = float((hippo & brain).sum() / brain.sum())
        rows.append({"ptid": df.iloc[i]["ptid"], "label": "AD" if y else "CN", "cdr": df.iloc[i].get("cdr"),
                     "prob": prob, "correct": correct, "hippo_attention_share": share,
                     "hippo_volume_share": vol_share, "hippo_enrichment": share / vol_share})
        key = f"{'AD' if y else 'CN'}_{'correct' if correct else 'wrong'}"
        sums[key] = sums.get(key, 0) + cam
        counts[key] = counts.get(key, 0) + 1
        print(f"  {i + 1}/{len(df)} {df.iloc[i]['ptid']} {'AD' if y else 'CN'} p={prob:.2f} "
              f"enrichment={share / vol_share:.2f}", flush=True)

    reg = pd.DataFrame(rows)
    reg.to_csv(os.path.join(a.out, "subject_attention.csv"), index=False)
    maps = {k: (s / counts[k]).astype(np.float32) for k, s in sums.items()}
    for k, m in maps.items():
        nib.save(nib.Nifti1Image(m, ref_aff), os.path.join(a.out, f"mean_gradcam_{k}.nii.gz"))
    mean_brain = (brain_sum / len(df)).astype(np.float32)
    figure(mean_brain, maps, center_l, os.path.join(a.out, "gradcam_figure.png"))

    enr = reg["hippo_enrichment"]
    t, p = sps.wilcoxon(enr - 1.0) if len(enr) > 5 else (np.nan, np.nan)
    summary = {
        "n_subjects": int(len(reg)), "n_models": len(paths), "threshold": a.threshold,
        "hippo_enrichment_mean": float(enr.mean()), "hippo_enrichment_median": float(enr.median()),
        "hippo_enrichment_wilcoxon_p_vs_1": float(p),
        "hippo_enrichment_by_group": {f"{lab}_{'correct' if cor else 'wrong'}": round(float(v), 3)
                                      for (lab, cor), v in reg.groupby(["label", "correct"])["hippo_enrichment"].mean().items()},
        "randomisation_check_mean_spearman": float(np.nanmean(sanity)) if sanity else None,
        "randomisation_check_note": "near 0 = maps depend on the learned weights (passes the sanity check)",
    }
    if gates:
        g = np.array(gates)
        summary["mean_gate"] = {"global": float(g[:, 0].mean()), "local": float(g[:, 1].mean())}
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"[explain] wrote {a.out}/summary.json, subject_attention.csv, mean_gradcam_*.nii.gz, gradcam_figure.png")


if __name__ == "__main__":
    main()
