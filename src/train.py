"""
Train DS-ConvFormer.

Stage 1 (AD vs CN pre-training):
  python src/train.py --config configs/default.yaml --stage adcn --seed 0
Stage 2 (sMCI vs pMCI fine-tuning, one run per fold and seed):
  python src/train.py --config configs/default.yaml --stage mci --fold 0 --seed 0 \
      --init runs/adcn_seed0/best.pt

Cross-validation for model selection (AD/CN, uses adcn_cv{k}_*.tsv from make_cv_folds.py):
  python src/train.py --config configs/oasis_v2.yaml --stage adcn --cv --fold 0 --seed 0
  -> runs_.../adcn_cv0_seed0/ with best.pt, history.csv, val_preds.csv (out-of-fold predictions), done.json

Every run calls the leakage checker first and stops if it fails.
"""
from __future__ import annotations

import os as _os
# Limit math-library threads BEFORE numpy/torch load: avoids "OpenBLAS error: Memory allocation still failed"
# on Windows laptops with little free RAM / page file.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from dataset import MRIDataset, NormStats  # noqa: E402
from losses import aux_loss, build_criterion  # noqa: E402
from model import DSConvFormer, ModelConfig, count_params, load_medicalnet_weights  # noqa: E402
from splits import check_leakage  # noqa: E402


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def read(p):
    return pd.read_csv(p, sep="\t")


def load_stage_tables(cfg, stage, fold, cv=False):
    d = cfg["splits_dir"]
    # MCI test set (ADNI). For AD/CN-only cohorts such as OASIS-1, the AD/CN test split plays that role.
    test = read(f"{d}/mci_test.tsv") if os.path.exists(f"{d}/mci_test.tsv") else read(f"{d}/adcn_test.tsv")
    if stage == "adcn" and cv:
        train, val = read(f"{d}/adcn_cv{fold}_train.tsv"), read(f"{d}/adcn_cv{fold}_val.tsv")
        check_leakage(train, val, test, pretrain=pd.concat([train, val]))
    elif stage == "adcn":
        train, val = read(f"{d}/adcn_train.tsv"), read(f"{d}/adcn_val.tsv")
        check_leakage(train, val, test, pretrain=pd.concat([train, val]))
    else:
        train, val = read(f"{d}/mci_fold{fold}_train.tsv"), read(f"{d}/mci_fold{fold}_val.tsv")
        pre = pd.concat([read(f"{d}/adcn_train.tsv"), read(f"{d}/adcn_val.tsv")])
        check_leakage(train, val, test, pretrain=pre)
    return train, val


def to_device(batch, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def predict(model, loader, dev, amp):
    model.eval()
    logits, ys, ptids = [], [], []
    for b in loader:
        b = to_device(b, dev)
        with torch.autocast(device_type=dev.type, enabled=amp):
            out = model(b["image"], b["left"], b["right"], b["clinical"])
        logits.append(out["logit"].float().cpu())
        ys.append(b["label"].cpu())
        ptids += b["ptid"]
    return torch.cat(logits).numpy(), torch.cat(ys).numpy(), ptids


def metrics(logits, y, thr=0.5):
    p = 1 / (1 + np.exp(-logits))
    auc = roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan")
    return {"auc": float(auc), "balanced_accuracy": float(balanced_accuracy_score(y, p >= thr))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--stage", choices=["adcn", "mci"], required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="checkpoint to start from (stage-1 best.pt for stage mci)")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override config (useful for smoke tests)")
    ap.add_argument("--cv", action="store_true", help="AD/CN cross-validation: use adcn_cv{fold}_train/val.tsv")
    ap.add_argument("--resume", action="store_true",
                    help="continue from last.pt in the run folder (saved after every epoch) if it exists")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    tcfg, scfg = cfg["train"], cfg[f"stage_{a.stage}"]
    epochs = a.epochs or tcfg["epochs"]
    set_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"

    if a.run_name:
        name = a.run_name
    elif a.stage == "adcn":
        name = f"adcn_cv{a.fold}_seed{a.seed}" if a.cv else f"adcn_seed{a.seed}"
    else:
        name = f"mci_fold{a.fold}_seed{a.seed}"
    out_dir = os.path.join(cfg["out_dir"], name)
    os.makedirs(out_dir, exist_ok=True)

    train_df, val_df = load_stage_tables(cfg, a.stage, a.fold, a.cv)
    stats = NormStats.from_train(train_df)          # training-set statistics only
    stats.save(os.path.join(out_dir, "norm_stats.json"))

    mc = ModelConfig(**cfg["model"])
    ds_kw = dict(img_size=mc.img_size, patch_size=mc.patch_size, cache_dir=cfg.get("cache_dir"),
                 hippo_voxel=(cfg.get("data") or {}).get("hippo_voxel"))
    tr_ds = MRIDataset(train_df, stats, train=True, seed=a.seed, **ds_kw)
    va_ds = MRIDataset(val_df, stats, train=False, **ds_kw)
    nw = tcfg["num_workers"]
    tr_dl = DataLoader(tr_ds, tcfg["batch_size"], shuffle=True, num_workers=nw, drop_last=len(tr_ds) > tcfg["batch_size"],
                       pin_memory=amp, persistent_workers=nw > 0)
    va_dl = DataLoader(va_ds, tcfg["batch_size"], shuffle=False, num_workers=nw, pin_memory=amp)

    model = DSConvFormer(mc)
    if a.init:
        sd = torch.load(a.init, map_location="cpu")["model"]
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[init] loaded {a.init} (missing={len(missing)}, unexpected={len(unexpected)})")
        if a.stage == "mci":
            model.reset_head()
    elif cfg.get("medicalnet_weights"):
        keys = load_medicalnet_weights(model, cfg["medicalnet_weights"])
        print(f"[init] MedicalNet: loaded {len(keys)} conv tensors")
    model.to(dev)
    print(f"[model] {count_params(model) / 1e6:.1f}M parameters on {dev}")

    y_tr = train_df["label"].map({"sMCI": 0, "pMCI": 1, "CN": 0, "AD": 1}).values
    crit = build_criterion(tcfg["loss"], int(y_tr.sum()), int(len(y_tr) - y_tr.sum()),
                           tcfg["focal_gamma"], tcfg["label_smoothing"])

    opt = torch.optim.AdamW(model.param_groups(scfg["lr_enc"], scfg["lr_fusion"], scfg["lr_head"]))
    steps_per_epoch = max(1, math.ceil(len(tr_dl) / tcfg["accum_steps"]))
    total, warm = epochs * steps_per_epoch, tcfg["warmup_epochs"] * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(enabled=amp)

    best, best_ep, history, start_ep = -1.0, -1, [], 0
    sel = tcfg["select_metric"]
    last_path = os.path.join(out_dir, "last.pt")
    if a.resume and os.path.exists(last_path):
        st = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        best, best_ep, history, start_ep = st["best"], st["best_ep"], st["history"], st["epoch"] + 1
        random.setstate(st["py_rng"]); np.random.set_state(st["np_rng"]); torch.set_rng_state(st["torch_rng"])
        print(f"[resume] continuing from epoch {start_ep} (best val {sel} {best:.4f} at epoch {best_ep})")
    for ep in range(start_ep, epochs):
        model.set_early_frozen(ep < scfg["freeze_early_epochs"])
        model.train()
        t0, run_loss = time.time(), 0.0
        opt.zero_grad(set_to_none=True)
        for it, b in enumerate(tr_dl):
            b = to_device(b, dev)
            img, left, right, clin, y = b["image"], b["left"], b["right"], b["clinical"], b["label"]
            lam = 1.0
            if tcfg["mixup_alpha"] > 0:
                lam = float(np.random.beta(tcfg["mixup_alpha"], tcfg["mixup_alpha"]))
                perm = torch.randperm(y.shape[0], device=dev)
                img, left, right = [lam * t + (1 - lam) * t[perm] for t in (img, left, right)]
                clin, y = lam * clin + (1 - lam) * clin[perm], lam * y + (1 - lam) * y[perm]
            with torch.autocast(device_type=dev.type, enabled=amp):
                out = model(img, left, right, clin)
                loss = crit(out["logit"].float(), y)
                if tcfg["aux_weight"] > 0 and lam == 1.0:
                    loss = loss + tcfg["aux_weight"] * aux_loss(out["aux"].float(), b["aux"], b["aux_mask"])
            scaler.scale(loss / tcfg["accum_steps"]).backward()
            if (it + 1) % tcfg["accum_steps"] == 0 or it + 1 == len(tr_dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            run_loss += loss.item()

        vl, vy, vp = predict(model, va_dl, dev, amp)
        m = metrics(vl, vy)
        rec = {"epoch": ep, "loss": run_loss / max(1, len(tr_dl)), **{f"val_{k}": v for k, v in m.items()},
               "time_s": round(time.time() - t0, 1)}
        history.append(rec)
        print(json.dumps(rec))
        pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)  # survives a closed terminal
        score = m[sel] if not np.isnan(m[sel]) else -1
        # selection: "best" = keep the epoch with the highest validation score (early stopping);
        #            "last" = train a fixed number of epochs and keep the final model (no selection on
        #                     validation, so out-of-fold scores are not optimistically biased)
        keep_last = tcfg.get("selection", "best") == "last"
        if keep_last or score > best:
            best, best_ep = score, ep          # in "last" mode this simply tracks the latest epoch
            torch.save({"model": model.state_dict(), "model_cfg": asdict(mc), "epoch": ep, "val": m,
                        "stage": a.stage, "fold": a.fold, "seed": a.seed}, os.path.join(out_dir, "best.pt"))
            # validation predictions of the kept epoch (= out-of-fold predictions in CV mode)
            pd.DataFrame({"ptid": vp, "label": vy.astype(int), "logit": vl}).to_csv(
                os.path.join(out_dir, "val_preds.csv"), index=False)
        elif ep - best_ep >= tcfg["patience"] and ep + 1 >= tcfg.get("min_epochs", 0):
            print(f"[early stop] no {sel} improvement for {tcfg['patience']} epochs")
            break
        # full training state after every epoch, so a crash or closed terminal can resume (--resume)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep, "best": best, "best_ep": best_ep,
                    "history": history, "py_rng": random.getstate(), "np_rng": np.random.get_state(),
                    "torch_rng": torch.get_rng_state()}, last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)

    pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)
    if os.path.exists(last_path):
        os.remove(last_path)  # finished: the resume state is no longer needed (saves ~0.4 GB per run)
    with open(os.path.join(out_dir, "done.json"), "w") as f:
        json.dump({"best_" + sel: best, "best_epoch": best_ep, "epochs_run": len(history)}, f)
    print(f"[done] {'final' if tcfg.get('selection', 'best') == 'last' else 'best'} val {sel} = {best:.4f} "
          f"at epoch {best_ep} -> {out_dir}/best.pt")


if __name__ == "__main__":
    main()
