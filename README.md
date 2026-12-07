# Pneumonia Detection from Chest X-Rays with Deep Transfer Learning

Machine Learning Engineer capstone project. A VGG16 model, fine-tuned in two stages on the NIH ChestX-ray14 dataset, predicts whether a frontal chest X-ray carries the `Pneumonia` label. The full pipeline runs on Amazon SageMaker: ingestion, patient-level splitting, training, held-out testing, statistical analysis, Grad-CAM interpretability and cleanup.

> **Intended use:** research and decision-support exploration only. The model is **not** suitable for diagnosis or clinical triage (see [Results](#results)).

## Contents

| Path | Description |
|---|---|
| `capstone_final.ipynb` | The main notebook: report text, code, saved outputs, statistical analysis and charts |
| `project_report.pdf` | Written project report, built from the notebook's figures and tables with `build_report.py` |
| `build_report.py` | Rebuilds `project_report.pdf` from `images/` and `csv/` (Grad-CAM and false-positive numbers are computed from the CSVs) |
| `check_submission.py` | Checks that every file listed in this README exists and that the notebook has no stale cells |
| `code/preprocess.py` | SageMaker Processing script: patient-level split, 224x224 grayscale PNGs, manifests (supplied; launched by the notebook) |
| `code/train.py` | SageMaker training script: VGG16 / DenseNet121 / ResNet50, two-stage fine-tuning, early stopping on AP (**written by the notebook** in Phases 4-6) |
| `code/inference.py` | Inference script used for local scoring of the test set (supplied; used by the notebook) |
| `code/requirements.txt` | Python dependencies for the scripts |
| `images/` | Figures produced by the notebook (listed below) |
| `csv/` | Tables produced by the notebook (listed below) |
| `state.json` | Saved S3 locations and job names so the notebook survives restarts (created at run time; not needed to read the results) |

## Results

Held-out test set: 15,774 images, 4,400 patients, 209 positives (1.32% prevalence). The threshold 0.6722 was chosen on the validation set only. Intervals are 95% patient-level bootstrap intervals (2,000 resamples).

| Metric | Estimate | 95% CI | Reference |
|---|---:|---|---|
| ROC-AUC | 0.6647 | 0.6239 to 0.7050 | chance 0.50 |
| Average Precision | 0.0278 | 0.0213 to 0.0391 | no-skill 0.0132 |
| Recall | 0.0957 | 0.0545 to 0.1422 | |
| Precision | 0.0362 | 0.0216 to 0.0519 | |
| F1 | 0.0525 | 0.0317 to 0.0719 | CheXNet radiologists 0.387 (different test set) |

Confusion matrix at the validation threshold: TP = 20, FP = 533, FN = 189, TN = 15,032.

| Solution | Val AP | Test AP | Test AUC |
|---|---:|---:|---:|
| Metadata-only logistic regression (age, sex, view) | n/a | 0.0174 | 0.568 |
| VGG16, frozen backbone (best epoch 5) | 0.0229 | not scored | not scored |
| VGG16, last block fine-tuned (best epoch 16, final) | 0.0272 | 0.0278 | 0.665 |

**Summary.** The model is significantly better than chance and significantly better than the metadata-only baseline, but it falls far short of the 0.387 radiologist F1 and does not solve the problem as defined.

**Key limitations.**
- Labels are text-mined from radiology reports, so they are noisy.
- AP (portable) films are over-represented among positives. At the chosen threshold the false-positive rate is 8.5% on AP films versus 0.5% on PA films, and recall on PA films is 0 of 107.
- Grad-CAM evidence is qualitative: it uses a rough two-ellipse lung mask and 20 images per group (only 20 true positives exist at the chosen threshold). The notebook and report give the lung and border statistics for four groups: true positives, false negatives, true negatives and top false positives.
- Predicted probabilities are not calibrated: almost no test predictions fall below about 0.38.
- Only 209 test positives, one backbone, one seed, one institution.

## Environment

- **Notebook instance:** an Amazon SageMaker notebook instance with the `conda_pytorch` kernel (Python 3.10) and an IAM role with access to S3 and SageMaker.
- **Processing job:** `ml.c5.4xlarge`. **Training job:** `ml.g4dn.xlarge` GPU, SageMaker PyTorch estimator, framework 2.1, Python 3.10 (about 8,400 seconds).
- **Python packages used in the notebook:** `sagemaker`, `boto3`, `torch`, `torchvision`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `Pillow` (see `code/requirements.txt` for the script dependencies).
- **Report builder (any machine):** `pip install reportlab pillow pandas scipy`.
- **Seed:** `SEED = 42`.
- **Cost:** training and processing are billable. Phase 8 of the notebook deletes endpoints, endpoint configurations and models and verifies that none remain.

## Data

NIH ChestX-ray14 (Wang et al., 2017): 112,120 frontal chest X-rays from about 30,000 patients, with 14 thoracic finding labels mined from radiology reports. The notebook obtains the images and `Data_Entry_2017_v2020.csv` from a pinned commit of the Hugging Face mirror `alkzar90/NIH-Chest-X-ray-dataset`. The target is binary: 1 if `Pneumonia` appears in `Finding Labels`, otherwise 0. Check the dataset's original terms of use before redistributing any images.

| Split | Images | Patients | Positives | Prevalence |
|---|---:|---:|---:|---:|
| Train | 80,629 | 22,000 | 1,047 | 1.30% |
| Validation | 15,717 | 4,405 | 175 | 1.11% |
| Test | 15,774 | 4,400 | 209 | 1.32% |

## How to run

1. Create a SageMaker notebook instance, open a terminal, and place `capstone_final.ipynb` and the `code/` folder in `~/SageMaker`.
2. Open the notebook with the `conda_pytorch` kernel and run the cells **in order** (**Restart and Run All**). The notebook creates the `images/` and `csv/` folders next to itself.
3. **Phase 0:** sets `SEED`, paths and loads or creates `state.json`.
4. **Phases 1-3:** downloads and processes the data. The cell is safe to re-run: it skips work if a valid split already exists in S3 and re-attaches to a running job. Set `FORCE_PREPROCESSING = True` only to rebuild the split.
5. **Phases 4-6:** writes `code/train.py` and launches training. Training is skipped when a model matching the current data and code already exists. Set `FORCE_TRAINING = True` to retrain anyway (`RUN_TRAINING` is computed automatically).
6. **Phase 7:** scores the test set locally from the saved model (predictions are cached), then runs the metrics, evaluation charts, statistical analysis, Grad-CAM, false-positive label analysis and view/device analysis.
7. **Phase 8:** deletes any endpoint, endpoint configuration and model and verifies that none remain.
8. Save the notebook with its outputs, then copy `images/` and `csv/` next to `build_report.py` and run:

```bash
python check_submission.py          # verifies files and stale cells
python build_report.py --root . --out project_report.pdf
```

The first full run downloads the dataset from Hugging Face and needs several hours and enough S3 space for the raw archives; later runs reuse cached results. Re-running only the Grad-CAM, false-positive and summary cells takes a few minutes and uses the cached test predictions and saved model.

## Figures in `images/` (14 files)

| File | Content |
|---|---|
| `eda_overview.png` | Prevalence, age, view position and images per patient |
| `training_curves.png` | Loss, validation AP and validation AUC per epoch |
| `pr_curve_test.png` | Test precision-recall curve |
| `evaluation_overview.png` | ROC, score distributions, confusion matrix, threshold sweep |
| `bootstrap_distributions.png` | Bootstrap distribution of each metric with reference lines |
| `model_vs_baseline.png` | Paired differences between the image model and the metadata baseline |
| `subgroup_performance.png` | AUC and AP by view position and sex |
| `false_positive_labels.png` | NIH labels among false positives versus true negatives; false positives per patient |
| `view_position_summary.png` | AP versus PA false-positive rate, mean score and AUC |
| `gradcam_positives.png` | Grad-CAM for the 20 true positives |
| `gradcam_false_negatives.png` | Grad-CAM for a random sample of 20 false negatives |
| `gradcam_random_negatives.png` | Grad-CAM for 20 random true negatives |
| `gradcam_top_false_positives.png` | Grad-CAM for the 20 highest-scoring false positives |
| `gradcam_enrichment_boxplot.png` | Lung and border enrichment by group; patients behind the top false positives |

## Tables in `csv/` (18 files, plus one conditional)

| File | Content |
|---|---|
| `eda_split_summary.csv` | Split sizes, prevalence and demographics |
| `training_history.csv` | Per-epoch training and validation metrics |
| `test_metrics_point_estimates.csv` | Test metrics at the validation threshold |
| `test_metrics_with_ci.csv` | Test metrics with patient-level bootstrap intervals |
| `threshold_sweep.csv` | Precision, recall and F1 by threshold |
| `model_vs_chance.csv`, `model_vs_baseline.csv` | Significance against chance and against the metadata baseline |
| `subgroup_ci.csv`, `subgroup_patient_gender.csv`, `subgroup_view_position.csv` | Subgroup performance |
| `gradcam_heat_metrics.csv` | Per-image Grad-CAM heat metrics (four groups) |
| `gradcam_group_counts.csv` | Images, distinct patients and valid CAM maps per group |
| `gradcam_stat_tests.csv` | Mann-Whitney and Wilcoxon tests on enrichment |
| `fp_label_frequency.csv` | NIH label frequency among false positives versus true negatives |
| `fp_vs_tn_stats.csv` | Odds ratio, clustered CI, patients behind the false positives |
| `view_position_summary.csv` | AP versus PA summary |
| `device_annotation_template.csv` | Template for manual device labelling |
| `device_proxy_summary.csv` | Device-proxy comparison (written only when the proxy yields two groups) |

## References

- Wang, X. et al. (2017). *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks.* CVPR.
- Rajpurkar, P. et al. (2017). *CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning.* arXiv:1711.05225.
- Simonyan, K. and Zisserman, A. (2015). *Very Deep Convolutional Networks for Large-Scale Image Recognition.* ICLR.
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.* ICCV.
- Saito, T. and Rehmsmeier, M. (2015). *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets.* PLoS ONE.
