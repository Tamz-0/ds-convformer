"""Cross-platform (Windows / Linux / macOS) end-to-end smoke test on synthetic data.

    python tests/run_smoke_test.py

Also prints whether PyTorch can see the GPU and how much memory one training step uses
with configs/rtx3050.yaml, so you know the real configuration fits before ADNI data arrives.
"""
import glob
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
PY = sys.executable


def run(*args):
    print("\n>>", " ".join(args), flush=True)
    r = subprocess.run([PY, *args])
    if r.returncode != 0:
        sys.exit(f"FAILED: {' '.join(args)}")


def gpu_check():
    import torch
    print(f"PyTorch {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("WARNING: no GPU visible - install the CUDA build of PyTorch (see README).")
        return
    print("GPU:", torch.cuda.get_device_name(0))
    import yaml
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from model import DSConvFormer, ModelConfig
    cfg = yaml.safe_load(open("configs/rtx3050.yaml"))
    mc = ModelConfig(**cfg["model"])
    bs = cfg["train"]["batch_size"]
    m = DSConvFormer(mc).cuda()
    opt = torch.optim.AdamW(m.parameters(), 1e-4)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(2):
        with torch.autocast("cuda"):
            out = m(torch.randn(bs, 1, mc.img_size, mc.img_size, mc.img_size, device="cuda"),
                    torch.randn(bs, 1, mc.patch_size, mc.patch_size, mc.patch_size, device="cuda"),
                    torch.randn(bs, 1, mc.patch_size, mc.patch_size, mc.patch_size, device="cuda"),
                    torch.randn(bs, 4, device="cuda"))
            loss = out["logit"].float().mean() + out["aux"].float().mean()
        loss.backward()
        opt.step()
        opt.zero_grad()
    peak = torch.cuda.max_memory_allocated() / 2**30
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"rtx3050.yaml: peak GPU memory {peak:.2f} GB of {total:.2f} GB "
          f"(img_size={mc.img_size}, batch={bs}) -> {'OK' if peak < total * 0.9 else 'TOO BIG, lower img_size'}")


if __name__ == "__main__":
    gpu_check()
    run("tests/make_synthetic.py", "--out", "synthetic", "--n", "40")
    run("src/labels.py", "--adnimerge", "synthetic/ADNIMERGE.csv", "--caps", "synthetic/caps",
        "--volumes", "synthetic/volumes.csv", "--out", "synthetic/labels")
    run("src/splits.py", "--mci", "synthetic/labels/mci.tsv", "--adcn", "synthetic/labels/adcn.tsv",
        "--out", "synthetic/splits", "--k", "3")
    run("src/train.py", "--config", "configs/smoke.yaml", "--stage", "adcn", "--seed", "0")
    for seed in ("0", "1"):
        run("src/train.py", "--config", "configs/smoke.yaml", "--stage", "mci", "--fold", "0",
            "--seed", seed, "--init", "synthetic/runs/adcn_seed0/best.pt")
    run("src/evaluate.py", "--config", "configs/smoke.yaml", "--checkpoints",
        "synthetic/runs/mci_fold0_seed*/best.pt", "--val", "synthetic/splits/mci_fold0_val.tsv",
        "--test", "synthetic/splits/mci_test.tsv", "--n-boot", "200", "--out", "synthetic/results")
    run("src/explain.py", "--checkpoint", "synthetic/runs/mci_fold0_seed0/best.pt",
        "--data", "synthetic/splits/mci_test.tsv", "--atlas", "synthetic/atlas.nii.gz",
        "--atlas-labels", "synthetic/atlas_labels.csv", "--out", "synthetic/results/explain")
    run("tests/test_leakage.py")
    print("\nSMOKE TEST PASSED (synthetic data only - these numbers are not results)")
