#!/usr/bin/env bash
# End-to-end smoke test on synthetic data (CPU, a few minutes). Checks that every script runs.
set -euo pipefail
cd "$(dirname "$0")/.."

python tests/make_synthetic.py --out synthetic --n 40
python src/labels.py --adnimerge synthetic/ADNIMERGE.csv --caps synthetic/caps \
    --volumes synthetic/volumes.csv --out synthetic/labels
python src/splits.py --mci synthetic/labels/mci.tsv --adcn synthetic/labels/adcn.tsv \
    --out synthetic/splits --k 3

python src/train.py --config configs/smoke.yaml --stage adcn --seed 0
for seed in 0 1; do
  python src/train.py --config configs/smoke.yaml --stage mci --fold 0 --seed $seed \
      --init synthetic/runs/adcn_seed0/best.pt
done

python src/evaluate.py --config configs/smoke.yaml --checkpoints "synthetic/runs/mci_fold0_seed*/best.pt" \
    --val synthetic/splits/mci_fold0_val.tsv --test synthetic/splits/mci_test.tsv --n-boot 200 \
    --out synthetic/results
python src/explain.py --checkpoint synthetic/runs/mci_fold0_seed0/best.pt \
    --data synthetic/splits/mci_test.tsv --atlas synthetic/atlas.nii.gz \
    --atlas-labels synthetic/atlas_labels.csv --out synthetic/results/explain

python tests/test_leakage.py
echo "SMOKE TEST PASSED"
