# DS-ConvFormer

Dual-stream CNN–Transformer for predicting MCI-to-Alzheimer's conversion (sMCI vs. pMCI within 36 months)
from a single baseline T1-weighted MRI, with a leakage-free protocol, external validation and quantitative
explainability.

```
src/
  labels.py     ADNIMERGE.csv -> sMCI/pMCI and AD/CN label tables (+ image paths, FastSurfer volumes)
  splits.py     subject-level splits + automatic leakage checker
  dataset.py    MRI loading, hippocampal patch cropping, augmentation, train-only normalisation
  model.py      DS-ConvFormer (global ResNet-18+SE, local hippocampal CNN, cross-attention, FiLM, aux head)
  losses.py     focal / weighted BCE with label smoothing, auxiliary volume loss
  train.py      stage 1 (AD vs CN) and stage 2 (sMCI vs pMCI) training
  baselines.py  hippocampal-volume logistic regression, voxel linear SVM
  evaluate.py   ensemble, temperature scaling, bootstrap CIs, DeLong / McNemar, external cohorts
  explain.py    3D Grad-CAM, atlas-region attention, attention-volume correlation, randomisation check
configs/        default.yaml (real data), smoke.yaml (synthetic test)
tests/          synthetic data generator, end-to-end smoke test, leakage-checker tests
```

## 1. Install

```bash
pip install -r requirements.txt
# preprocessing tools (Linux): https://aramislab.paris.inria.fr/clinica/docs/public/latest/
pip install clinica clinicadl
```

Check the pipeline runs before using real data (CPU, about 5 minutes):

```bash
bash tests/run_smoke_test.sh
```

## 2. Preprocess ADNI (and AIBL)

```bash
clinica convert adni-to-bids  ADNI_raw/ ADNI_clinical/ bids/
clinica run t1-linear bids/ caps/            # N4 bias correction + affine to MNI152NLin2009cSym + crop
clinicadl quality-check t1-linear caps/ qc.tsv
```
Optional: skull-strip with HD-BET or SynthStrip, and run FastSurfer to get a CSV with
`ptid, hippo_l, hippo_r` (hippocampal volumes in mm³) for the auxiliary task and baseline B1.

**Check the hippocampal patch centres once.** `HIPPO_MNI` in `src/dataset.py` holds approximate MNI
coordinates. Open one preprocessed scan with the left patch outlined (or compare with your atlas's
hippocampus label) and adjust if the 48 mm patch doesn't cover the hippocampus.

## 3. Labels and splits

```bash
python src/labels.py --adnimerge ADNIMERGE.csv --caps caps/ --volumes fastsurfer_volumes.csv --out data/labels
python src/splits.py --mci data/labels/mci.tsv --adcn data/labels/adcn.tsv --out data/splits --k 5
```
Build the AIBL table the same way (same 36-month rule) and keep it aside as the external set.

## 4. Train

```bash
# stage 1: AD vs CN pre-training (MCI test subjects are removed automatically)
python src/train.py --config configs/default.yaml --stage adcn --seed 0

# stage 2: sMCI vs pMCI, 5 seeds per fold
for s in 0 1 2 3 4; do
  python src/train.py --config configs/default.yaml --stage mci --fold 0 --seed $s --init runs/adcn_seed0/best.pt
done
```
Every run starts with the leakage checker and stops if any check fails. Optional MedicalNet weights:
set `medicalnet_weights:` in the config (only conv weights transfer, since the model uses GroupNorm).
GPU memory: `img_size: 128` needs about 24 GB at batch size 4; use `img_size: 96` on a 12 GB GPU.

## 5. Evaluate

```bash
python src/baselines.py --train data/splits/mci_fold0_train.tsv --val data/splits/mci_fold0_val.tsv \
    --test data/splits/mci_test.tsv --out results/baseline_preds.csv
python src/evaluate.py --config configs/default.yaml --checkpoints "runs/mci_fold0_seed*/best.pt" \
    --val data/splits/mci_fold0_val.tsv --test data/splits/mci_test.tsv \
    --external aibl=data/labels/aibl_mci.tsv --baselines results/baseline_preds.csv --tta --out results/
```
Temperature and threshold are fitted on the validation set only, then frozen for test and external sets.

## 6. Explain

```bash
python src/explain.py --checkpoint runs/mci_fold0_seed0/best.pt --data data/splits/mci_test.tsv \
    --atlas AAL3v1_1mm.nii.gz --atlas-labels aal3_labels.csv --out results/explain
```
The atlas must be in the same MNI space as the t1-linear images. `aal3_labels.csv` needs columns `index,name`.

## 7. Ablations (paper Table 3)

Copy `configs/default.yaml` and change one flag per run:

| Ablation | Config change |
|---|---|
| Global stream only (improved 3D ResNet) | `use_local: false` |
| Local stream only | `use_global: false` |
| Concatenation instead of cross-attention | `use_cross_attn: false` |
| No asymmetry tokens | `use_asymmetry: false` |
| MRI only (no FiLM) | `use_clinical: false` |
| No auxiliary volume task | `train.aux_weight: 0` |
| No AD/CN pre-training | stage 2 without `--init` |
| Weighted BCE instead of focal | `train.loss: bce` |
| Mixup | `train.mixup_alpha: 0.2` |

Use `--run-name` so ablation runs don't overwrite each other.

## Guardrails built in

- Subject-level splits; one baseline scan per subject; automatic leakage checker on every run
- AD/CN pre-training excludes every MCI test subject
- Hippocampal patches cropped at fixed atlas coordinates (no learned step)
- Clinical and volume normalisation statistics from the training fold only
- No cognitive scores (MMSE, CDR, ADAS) as inputs
- Threshold and temperature chosen on validation only; external cohorts never used for training or tuning
- No left-right flip augmentation (would erase the asymmetry signal)

ADNI data may not be redistributed: keep `data/`, `caps/` and `runs/` out of public repositories.
