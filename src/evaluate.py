"""
Evaluate a DS-ConvFormer ensemble on the internal test set and external cohorts.

  python src/evaluate.py --config configs/default.yaml \
      --checkpoints "runs/mci_fold0_seed*/best.pt" \
      --val data/splits/mci_fold0_val.tsv --test data/splits/mci_test.tsv \
      --external aibl=data/labels/aibl_mci.tsv --baselines results/baseline_preds.csv --out results/

Cross-validated models (OASIS AD/CN): the 5 fold models form the ensemble, and temperature + threshold
are fitted on their pooled OUT-OF-FOLD predictions (written by cv_summary.py) instead of a single val split:
  python src/evaluate.py --config configs/oasis_v2.yaml --checkpoints "runs_oasis_v2/adcn_cv*_seed0/best.pt" \
      --oof runs_oasis_v2/oof_preds.csv --test data_oasis/splits/adcn_test.tsv \
      --baselines results_oasis/baseline_preds.csv --out results_oasis_v2

What it does
  * runs every checkpoint (5 seeds = deep ensemble), optional test-time augmentation
  * fits temperature scaling + the Youden threshold on the VALIDATION set only, then freezes them
  * AUC, balanced accuracy, sensitivity, specificity, F1, MCC, Brier, ECE with 1000x bootstrap 95% CIs
  * DeLong (AUC) and McNemar (accuracy) tests against baseline predictions, Holm-corrected
  * saves per-subject predictions (probability + ensemble uncertainty), ROC and calibration plots
"""
from __future__ import annotations

import os as _os
# Limit math-library threads BEFORE numpy/torch load: avoids "OpenBLAS error: Memory allocation still failed"
# on Windows laptops with little free RAM / page file.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import stats as sps
from scipy.optimize import minimize_scalar
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             matthews_corrcoef, roc_auc_score, roc_curve)
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from dataset import MRIDataset, NormStats  # noqa: E402
from model import DSConvFormer, ModelConfig  # noqa: E402


# --------------------------------------------------------------------------- inference
@torch.no_grad()
def run_checkpoint(ckpt_path, df, cfg, dev, tta=False):
    ck = torch.load(ckpt_path, map_location="cpu")
    mc = ModelConfig(**ck["model_cfg"])
    model = DSConvFormer(mc)
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    stats = NormStats.load(os.path.join(os.path.dirname(ckpt_path), "norm_stats.json"))
    ds = MRIDataset(df, stats, mc.img_size, mc.patch_size, train=False, cache_dir=cfg.get("cache_dir"),
                    hippo_voxel=(cfg.get("data") or {}).get("hippo_voxel"))
    dl = DataLoader(ds, batch_size=cfg["train"]["batch_size"], num_workers=cfg["train"]["num_workers"])
    shifts = [(0, 0, 0)] + ([(2, 0, 0), (0, 2, 0), (0, 0, 2), (-2, 0, 0)] if tta else [])
    logits, ptids = [], []
    for b in dl:
        b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
        acc = 0
        for s in shifts:
            img = torch.roll(b["image"], shifts=s, dims=(2, 3, 4))
            acc = acc + model(img, b["left"], b["right"], b["clinical"])["logit"].float()
        logits.append((acc / len(shifts)).cpu())
        ptids += b["ptid"]
    return np.concatenate([l.numpy() for l in logits]), ptids


def ensemble_logits(ckpts, df, cfg, dev, tta):
    all_l = []
    for c in ckpts:
        l, ptids = run_checkpoint(c, df, cfg, dev, tta)
        all_l.append(l)
    return np.stack(all_l), ptids  # (n_models, n_subjects)


# --------------------------------------------------------------------------- calibration
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def fit_temperature(logits, y):
    def nll(t):
        p = np.clip(sigmoid(logits / t), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(minimize_scalar(nll, bounds=(0.2, 10), method="bounded").x)


def youden_threshold(p, y):
    fpr, tpr, thr = roc_curve(y, p)
    t = float(thr[np.argmax(tpr - fpr)])
    return t if np.isfinite(t) else 0.5   # degenerate validation set -> fall back to 0.5


def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


# --------------------------------------------------------------------------- metrics
def point_metrics(p, y, thr):
    yhat = (p >= thr).astype(int)
    tp, tn = ((yhat == 1) & (y == 1)).sum(), ((yhat == 0) & (y == 0)).sum()
    fp, fn = ((yhat == 1) & (y == 0)).sum(), ((yhat == 0) & (y == 1)).sum()
    return {
        "auc": roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
        "balanced_accuracy": balanced_accuracy_score(y, yhat),
        "pr_auc": average_precision_score(y, p) if len(np.unique(y)) == 2 else np.nan,
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "ppv": tp / max(tp + fp, 1),
        "npv": tn / max(tn + fn, 1),
        "f1": f1_score(y, yhat, zero_division=0),
        "mcc": matthews_corrcoef(y, yhat) if len(np.unique(yhat)) > 1 else 0.0,
        "brier": brier_score_loss(y, p),
        "ece": ece(p, y),
    }


def bootstrap_ci(p, y, thr, n=1000, seed=0):
    rng = np.random.RandomState(seed)
    base = point_metrics(p, y, thr)
    samples = {k: [] for k in base}
    for _ in range(n):
        idx = rng.randint(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        for k, v in point_metrics(p[idx], y[idx], thr).items():
            samples[k].append(v)
    return {k: {"value": float(base[k]), "ci_low": float(np.percentile(s, 2.5)),
                "ci_high": float(np.percentile(s, 97.5))} for k, s in samples.items()}


# --------------------------------------------------------------------------- statistical tests
def _midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def delong_test(y, p1, p2):
    """Two-sided DeLong test for two correlated AUCs (Sun & Xu fast algorithm)."""
    order = np.argsort(-y)
    y, preds = y[order], np.vstack([p1, p2])[:, order]
    m = int(y.sum())
    n = len(y) - m
    pos, neg = preds[:, :m], preds[:, m:]
    tx = np.array([_midrank(r) for r in pos])
    ty = np.array([_midrank(r) for r in neg])
    tz = np.array([_midrank(r) for r in preds])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(max(var, 1e-12))
    return float(aucs[0]), float(aucs[1]), float(2 * sps.norm.sf(abs(z)))


def mcnemar_test(y, yhat1, yhat2):
    c1, c2 = (yhat1 == y), (yhat2 == y)
    b, c = int((c1 & ~c2).sum()), int((~c1 & c2).sum())
    if b + c == 0:
        return 1.0
    return float(sps.binomtest(b, b + c, 0.5).pvalue)


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


# --------------------------------------------------------------------------- confusion matrix
def confusion(p, y, thr):
    yhat = (p >= thr).astype(int)
    return {"tn": int(((yhat == 0) & (y == 0)).sum()), "fp": int(((yhat == 1) & (y == 0)).sum()),
            "fn": int(((yhat == 0) & (y == 1)).sum()), "tp": int(((yhat == 1) & (y == 1)).sum())}


def print_confusion(cm, neg, pos, name):
    w = max(len(neg), len(pos), 9)
    print(f"[{name}] confusion matrix (rows = true, columns = predicted)")
    print(f"    {'':>{w}}  {'pred ' + neg:>{w + 5}}  {'pred ' + pos:>{w + 5}}")
    print(f"    {'true ' + neg:>{w}}  {cm['tn']:>{w + 5}}  {cm['fp']:>{w + 5}}")
    print(f"    {'true ' + pos:>{w}}  {cm['fn']:>{w + 5}}  {cm['tp']:>{w + 5}}")


def save_confusion_png(cm, neg, pos, name, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    m = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    rows = m.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(m / rows, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{m[i, j]}\n({m[i, j] / rows[i, 0]:.0%})", ha="center", va="center",
                    color="white" if m[i, j] / rows[i, 0] > 0.5 else "black", fontsize=11)
    ax.set_xticks([0, 1], [neg, pos])
    ax.set_yticks([0, 1], [neg, pos])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(name.replace("_", " "))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"confusion_matrix_{name}.png"), dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- plots
def save_plots(curves: dict, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[plots] matplotlib not installed - skipping")
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
    for name, (p, y) in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax[0].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
        edges = np.linspace(0, 1, 11)
        mids, obs = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (p > lo) & (p <= hi)
            if m.sum() >= 3:
                mids.append(p[m].mean())
                obs.append(y[m].mean())
        ax[1].plot(mids, obs, "o-", label=name)
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(xlabel="1 - specificity", ylabel="Sensitivity", title="ROC")
    ax[1].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[1].set(xlabel="Predicted probability of pMCI", ylabel="Observed fraction pMCI", title="Calibration")
    for a in ax:
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "roc_calibration.png"), dpi=200)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--checkpoints", required=True, help='glob, e.g. "runs/mci_fold0_seed*/best.pt"')
    ap.add_argument("--val", default=None, help="validation TSV used ONLY for temperature + threshold")
    ap.add_argument("--oof", default=None, help="CV out-of-fold predictions (oof_preds.csv from cv_summary.py); "
                                                 "replaces --val for temperature + threshold")
    ap.add_argument("--test", required=True)
    ap.add_argument("--external", nargs="*", default=[], help="name=path.tsv pairs, evaluated once")
    ap.add_argument("--baselines", default=None, help="CSV: ptid, <baseline1>, <baseline2>... probabilities on test")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = sorted(glob.glob(a.checkpoints))
    assert ckpts, f"no checkpoints match {a.checkpoints}"
    os.makedirs(a.out, exist_ok=True)
    lab = {"sMCI": 0, "pMCI": 1, "CN": 0, "AD": 1}
    print(f"[eval] ensemble of {len(ckpts)} models on {dev}")

    # ---- calibration on validation (or out-of-fold CV predictions) only
    if a.oof:
        oof = pd.read_csv(a.oof)
        v_logit, vy, src = oof["logit"].values, oof["label"].values.astype(int), f"{len(oof)} out-of-fold CV predictions"
    else:
        assert a.val, "give --val or --oof"
        val_df = pd.read_csv(a.val, sep="\t")
        vl, _ = ensemble_logits(ckpts, val_df, cfg, dev, a.tta)
        v_logit, vy, src = vl.mean(0), val_df["label"].map(lab).values, "validation"
    T = fit_temperature(v_logit, vy)
    thr = youden_threshold(sigmoid(v_logit / T), vy)
    print(f"[eval] temperature={T:.3f} threshold={thr:.3f} (fitted on {src})")

    sets = {"internal_test": pd.read_csv(a.test, sep="\t")}
    for e in a.external:
        n, p = e.split("=", 1)
        sets[n] = pd.read_csv(p, sep="\t")

    report, curves = {"n_models": len(ckpts), "temperature": T, "threshold": thr, "sets": {}}, {}
    for name, df in sets.items():
        L, ptids = ensemble_logits(ckpts, df, cfg, dev, a.tta)
        y = df["label"].map(lab).values
        probs_each = sigmoid(L / T)
        p = sigmoid(L.mean(0) / T)
        res = {"n": int(len(y)), "n_pos": int(y.sum()), "metrics": bootstrap_ci(p, y, thr, a.n_boot)}
        res["uncalibrated_ece"] = ece(sigmoid(L.mean(0)), y)
        labs = set(df["label"])
        neg, pos = ("CN", "AD") if labs <= {"CN", "AD"} else ("sMCI", "pMCI")
        res["confusion_matrix"] = {**confusion(p, y, thr), "negative_class": neg, "positive_class": pos,
                                   "threshold": thr}
        save_confusion_png(res["confusion_matrix"], neg, pos, name, a.out)
        pd.DataFrame({"ptid": ptids, "label": y, "prob": p, "uncertainty": probs_each.std(0),
                      "pred": (p >= thr).astype(int)}).to_csv(os.path.join(a.out, f"preds_{name}.csv"), index=False)

        if name == "internal_test" and a.baselines:
            b = pd.read_csv(a.baselines).set_index("ptid").loc[ptids]
            dl_p, mc_p = {}, {}
            for col in b.columns:
                _, auc_b, pv = delong_test(y, p, b[col].values)
                dl_p[col] = pv
                # baseline threshold 0.5 unless the CSV already holds 0/1 predictions
                mc_p[col] = mcnemar_test(y, (p >= thr).astype(int), (b[col].values >= 0.5).astype(int))
                res.setdefault("vs_baselines", {})[col] = {"baseline_auc": auc_b, "delong_p": pv,
                                                           "mcnemar_p": mc_p[col]}
            for col, v in holm(dl_p).items():
                res["vs_baselines"][col]["delong_p_holm"] = v
        report["sets"][name] = res
        curves[name] = (p, y)
        m = res["metrics"]
        print(f"[{name}] AUC {m['auc']['value']:.3f} [{m['auc']['ci_low']:.3f}-{m['auc']['ci_high']:.3f}]  "
              f"BACC {m['balanced_accuracy']['value']:.3f}  SEN {m['sensitivity']['value']:.3f}  "
              f"SPE {m['specificity']['value']:.3f}  PPV {m['ppv']['value']:.3f}  NPV {m['npv']['value']:.3f}  "
              f"PR-AUC {m['pr_auc']['value']:.3f}  ECE {m['ece']['value']:.3f}")
        print_confusion(res["confusion_matrix"], neg, pos, name)

    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(report, f, indent=2)
    save_plots(curves, a.out)
    print(f"[eval] wrote {a.out}/metrics.json, preds_*.csv, roc_calibration.png, confusion_matrix_*.png")


if __name__ == "__main__":
    main()
