# DS-ConvFormer

**A hippocampus-aware dual-stream CNN–Transformer for Alzheimer's disease detection from structural MRI, evaluated under a leakage-free protocol.**

DS-ConvFormer pairs a whole-brain 3D ResNet with a weight-shared encoder of mirrored left and right hippocampal patches (plus their absolute difference). The two streams are fused by cross-attention and conditioned on age, sex and education through FiLM. It trains on a 4 GB laptop GPU (NVIDIA RTX 3050).

Capstone project, School of Computer Science and Engineering, Lovely Professional University. Team: Taha Murad Zaman, Saket Kumar Singh, Raunak Raj, Soham Biswas and Utsav Mukherjee. Supervisor: Dr. Nahita Pathania.

---

## Results (OASIS-1, AD vs. cognitively normal)

**Cohort:** 198 subjects aged ≥60 (100 AD, of whom 70 have very mild dementia at CDR 0.5; 98 CN). The split is subject-level and stratified. 40 subjects (20 AD, 20 CN) are held out as the test set, which was opened **once**. Every modeling decision was made by 5-fold cross-validation on the other 158 subjects.

### Held-out test set (40 subjects)

| Model | AUC [95% CI] | Balanced acc. | Sens. / Spec. | DeLong p vs. ours (Holm) |
|---|---|---|---|---|
| Voxel SVM | 0.645 | 0.550 | 0.50 / 0.60 | 0.035 |
| Brain volume + logistic regression | 0.722 | 0.700 | 0.60 / 0.80 | 0.125 |
| **DS-ConvFormer (5-fold ensemble)** | **0.847** [0.707–0.947] | 0.700 | 0.65 / 0.75 | – |

<p align="center"><img src="docs/figures/roc_cm.png" width="560" alt="ROC curves and confusion matrix on the test set"></p>

### Ablations (5-fold CV, pooled out-of-fold AUC, 158 subjects)

| Variant | OOF AUC [95% CI] | ΔAUC | paired DeLong p |
|---|---|---|---|
| **Full DS-ConvFormer** | **0.764** [0.689–0.833] | – | – |
| without hippocampal (local) stream | 0.612 [0.517–0.697] | −0.152 | **0.001** |
| without clinical covariates (FiLM) | 0.691 [0.606–0.771] | −0.073 | **0.012** |
| without asymmetry tokens | 0.721 [0.642–0.797] | −0.043 | 0.148 |
| without cross-attention | 0.749 [0.669–0.821] | −0.015 | 0.588 |
| Brain volume + LR (baseline) | 0.733 [0.652–0.808] | −0.031 | 0.487 |

<p align="center"><img src="docs/figures/ablation.png" width="560" alt="Ablation results"></p>

### Explainability (occlusion sensitivity, test set)

72.6% of the model's evidence comes from the regions around the two hippocampi, which make up 12.4% of brain volume: a **5.8× enrichment**. The fusion gate weights the global and local streams equally (0.50 / 0.50). Grad-CAM of the global stream passed the randomisation sanity check (ρ = 0.13) but was diffuse, because its last feature map is only 3×3×3.

<p align="center"><img src="results_oasis_v3/occlusion/occlusion_figure.png" width="520" alt="Occlusion maps"></p>

**Limitations:** this is one small cohort, and the 40-subject test set gives wide confidence intervals. OASIS-1 is cross-sectional, so the model detects existing dementia rather than predicting future MCI-to-AD conversion. There is no external cohort yet, and the model's probabilities are not well calibrated.

### Configurations tried (all reported)

| Version | Change | Result |
|---|---|---|
| v1 | larger transformer, focal loss, early stopping on a 30-subject validation split | val AUC 0.619 ± 0.021 (5 seeds) |
| – | the validation split turned out to be unrepresentative (the brain-volume baseline scored 0.41 on it) | moved to 5-fold CV |
| v2 | smaller transformer, BCE, early stopping | CV AUC 0.672 (early stopping kept untrained epoch-1–3 models) |
| **v3** | same as v2, fixed 60 epochs, keep the final model | **CV AUC 0.764 → frozen** |

---

## Repository layout

```
src/
  oasis_prepare.py      OASIS-1 -> labels (CDR 0 = CN, CDR >= 0.5 = AD), age >= 60, subject-level splits
  make_cv_folds.py      5 stratified CV folds from the 158 non-test subjects
  splits.py             subject-level splitting + automatic leakage checker
  dataset.py            MRI loading, hippocampal patch cropping, augmentation, train-only normalisation
  model.py              DS-ConvFormer (global ResNet-18+SE+GN, shared local CNN, asymmetry tokens,
                        cross-attention fusion, gate, FiLM)
  losses.py             BCE / focal loss, auxiliary volume loss
  train.py              training (AMP, grad accumulation, --cv, crash-safe --resume)
  run_cv.py             runs all folds, skips finished ones, resumes automatically after a crash
  cv_summary.py         pooled out-of-fold AUC + bootstrap CI, per-fold table, baseline on the same folds
  baselines.py          brain-volume logistic regression, voxel linear SVM
  evaluate.py           fold ensemble, temperature + threshold from OOF predictions, bootstrap CIs,
                        DeLong / McNemar (Holm), confusion matrix
  explain_occlusion.py  occlusion-sensitivity maps and region ranking
  explain_oasis.py      Grad-CAM, hippocampal enrichment, randomisation check, fusion gate
  labels.py, explain.py ADNI versions (labels from ADNIMERGE, atlas-based Grad-CAM)
configs/
  oasis_v3.yaml         final configuration
  oasis_v3_no*.yaml     the four ablations
  oasis_v2.yaml, oasis_rtx3050.yaml (v1), default.yaml (ADNI), smoke.yaml (synthetic test)
tests/                  synthetic data generator, end-to-end smoke test, leakage-checker tests
runs_*/cv_summary.json  cross-validation summary of every run reported above
results_oasis_v3/       test metrics (metrics.json), figures, explainability summaries
docs/figures/           figures used in this README
```

## Reproduce

### 1. Install

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cu126   # pick the CUDA build for your GPU
pip install -r requirements.txt
python tests/run_smoke_test.py  # optional: full pipeline on synthetic data (CPU, a few minutes)
```

### 2. Data

Download OASIS-1 (cross-sectional, discs 1–12) from <https://sites.wustl.edu/oasisbrains/> and extract it into the project folder. You must accept the OASIS data use terms. **The data is not included in this repository.**

```bash
python src/oasis_prepare.py --oasis-root . --out data_oasis
python src/make_cv_folds.py --splits-dir data_oasis/splits
```

### 3. Cross-validation (model selection), about 5.5 h on an RTX 3050

```bash
python src/run_cv.py --config configs/oasis_v3.yaml --seed 0
```

The run is safe to restart: finished folds are skipped and an interrupted fold resumes from its last epoch.

### 4. Final test evaluation (run once, after the configuration is frozen)

```bash
python src/baselines.py --train data_oasis/splits/adcn_train.tsv --val data_oasis/splits/adcn_val.tsv \
    --test data_oasis/splits/adcn_test.tsv --cache-dir data_oasis/cache --out results_oasis/baseline_preds.csv
python src/evaluate.py --config configs/oasis_v3.yaml --checkpoints "runs_oasis_v3/adcn_cv*_seed0/best.pt" \
    --oof runs_oasis_v3/oof_preds.csv --test data_oasis/splits/adcn_test.tsv \
    --baselines results_oasis/baseline_preds.csv --out results_oasis_v3
```

### 5. Ablations and explainability

```bash
python src/run_cv.py --config configs/oasis_v3_noLocal.yaml --seed 0      # also noAsym, noXattn, noClinical
python src/explain_occlusion.py --checkpoints "runs_oasis_v3/adcn_cv*_seed0/best.pt" \
    --data data_oasis/splits/adcn_test.tsv --config configs/oasis_v3.yaml --out results_oasis_v3/occlusion
python src/explain_oasis.py --checkpoints "runs_oasis_v3/adcn_cv*_seed0/best.pt" \
    --data data_oasis/splits/adcn_test.tsv --config configs/oasis_v3.yaml --out results_oasis_v3/explain
```

Do not run training and explainability at the same time on a 4 GB GPU.

## Guardrails built in

- Subject-level splits, one scan per subject, and an automatic leakage checker before every run
- Model selection by cross-validation only; the test set is evaluated once
- Temperature and threshold fitted on out-of-fold predictions, never on test data
- Hippocampal patches cropped at fixed atlas coordinates (no learned step)
- Clinical normalisation statistics from the training fold only
- No cognitive scores (MMSE, CDR) as inputs
- No left-right flip augmentation, which would erase the asymmetry signal

## Future work: ADNI / AIBL

The code also supports the original target task, predicting MCI-to-AD conversion (sMCI vs. pMCI within 36 months) on ADNI with AIBL as an external cohort. That needs Clinica `t1-linear` preprocessing, `src/labels.py`, `configs/default.yaml` and two-stage training (`--stage adcn`, then `--stage mci --init ...`). ADNI and AIBL data may not be redistributed: keep `data/`, `caps/`, `bids/` and `runs/` out of public repositories.

## Acknowledgment

Data were provided by OASIS-1: Cross-Sectional (Principal Investigators: D. Marcus, R. Buckner, J. Csernansky, J. Morris; P50 AG05681, P01 AG03991, P01 AG026276, R01 AG021910, P20 MH071616, U24 RR021382). Reference: D. S. Marcus *et al.*, "Open Access Series of Imaging Studies (OASIS): Cross-sectional MRI data in young, middle aged, nondemented, and demented older adults," *J. Cognitive Neuroscience*, 19(9), 2007.

AI assistance was used for parts of the code, the writing and figure preparation. All experiments were run by the authors on their own hardware.
