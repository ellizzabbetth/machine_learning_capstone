# Pneumonia Detection from Chest X-Rays with Deep Transfer Learning

Machine Learning Engineer capstone project. A VGG16 model, fine-tuned in two stages on the NIH ChestX-ray14 dataset, predicts whether a frontal chest X-ray carries the `Pneumonia` label. The full pipeline runs on Amazon SageMaker: ingestion, patient-level splitting, training, held-out testing, statistical analysis, Grad-CAM interpretability and cleanup.

> **Intended use:** research and decision-support exploration only. The model is **not** suitable for diagnosis or clinical triage (see [Results](#results)).

## Contents

| Path | Description |
|---|---|
| `capstone_final.ipynb` | The main notebook: report text, code, outputs, statistical analysis and charts |
| `project_report.pdf` | Written project report (11 pages) covering definition, analysis, methodology, results and conclusion |
| `code/preprocess.py` | SageMaker Processing script: patient-level split, 224x224 grayscale PNGs, manifests (written by the notebook) |
| `code/train.py` | SageMaker training script: VGG16 / DenseNet121 / ResNet50, two-stage fine-tuning, early stopping on AP (written by the notebook) |
| `code/inference.py` | Inference script used for local scoring of the test set (written by the notebook) |
| `images/` | All figures produced by the notebook (see below) |
| `csv/` | All tables produced by the notebook (see below) |
| `state.json` | Saved S3 locations and job names so the notebook survives restarts (created at run time) |

The `code/` folder and `state.json` are created in `~/SageMaker` when the notebook is run; they are not stored separately in this folder.

## Results

Held-out test set: 15,774 images, 4,400 patients, 209 positives (1.32% prevalence). Threshold 0.6722 was chosen on the validation set only. Intervals are 95% patient-level bootstrap intervals (2,000 resamples).

| Metric | Estimate | 95% CI | Reference |
|---|---:|---|---|
| ROC-AUC | 0.6647 | 0.6239 to 0.7050 | chance 0.50 |
| Average Precision | 0.0278 | 0.0213 to 0.0391 | no-skill 0.0132 |
| Recall | 0.0957 | 0.0545 to 0.1422 | |
| Precision | 0.0362 | 0.0216 to 0.0519 | |
| F1 | 0.0525 | 0.0317 to 0.0719 | CheXNet radiologists 0.387 (different test set) |

| Solution | Val AP | Test AP | Test AUC |
|---|---:|---:|---:|
| Metadata-only logistic regression (age, sex, view) | n/a | 0.0174 | 0.568 |
| VGG16, frozen backbone (best epoch 5) | 0.0229 | not scored | not scored |
| VGG16, last block fine-tuned (best epoch 16, final) | 0.0272 | 0.0278 | 0.665 |

**Summary.** The model is significantly better than chance and significantly better than the metadata-only baseline, but it falls far short of the 0.387 radiologist F1 and does not solve the problem as defined.

**Key limitations.**
- Labels are text-mined from radiology reports, so they are noisy.
- AP (portable) films are over-represented among positives. At the chosen threshold the false-positive rate is 8.5% on AP films versus 0.5% on PA films, and recall on PA films is 0 of 107.
- Grad-CAM does not show consistent focus on the lungs for true positives.
- Only 209 test positives, one backbone, one seed, one institution.

## Environment

- **Notebook instance:** an Amazon SageMaker notebook instance with the `conda_pytorch` kernel (Python 3.10) and an IAM role with access to S3 and SageMaker.
- **Processing job:** `ml.c5.4xlarge`.
- **Training job:** `ml.g4dn.xlarge` GPU, SageMaker PyTorch estimator, framework 2.1, Python 3.10 (about 8,400 seconds, roughly 2.3 GPU-hours).
- **Python packages used in the notebook:** `sagemaker`, `boto3`, `torch`, `torchvision`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `Pillow`.
- **Seed:** `SEED = 42`.
- **Cost:** training and processing are billable. Phase 8 of the notebook deletes endpoints, endpoint configurations and models and verifies that none remain.

## Data

NIH ChestX-ray14 (Wang et al., 2017): 112,120 frontal chest X-rays from about 30,000 patients, with 14 thoracic finding labels mined from radiology reports. This project obtains the images and `Data_Entry_2017_v2020.csv` from a pinned commit of the Hugging Face mirror `alkzar90/NIH-Chest-X-ray-dataset`. The target is binary: 1 if `Pneumonia` appears in `Finding Labels`, otherwise 0. Please check the dataset's original terms of use before redistributing any images.

| Split | Images | Patients | Positives | Prevalence |
|---|---:|---:|---:|---:|
| Train | 80,629 | 22,000 | 1,047 | 1.30% |
| Validation | 15,717 | 4,405 | 175 | 1.11% |
| Test | 15,774 | 4,400 | 209 | 1.32% |

## How to run

1. Create a SageMaker notebook instance, open a terminal, and place `capstone_final.ipynb` in `~/SageMaker`.
2. Open the notebook with the `conda_pytorch` kernel and run the cells **in order**. The notebook creates the `images/` and `csv/` folders in its own directory.
3. **Phase 0:** sets `SEED`, paths and loads or creates `state.json`.
4. **Phases 1-3:** downloads and processes the data. The cell is safe to re-run. It skips work if a valid split already exists in S3 and re-attaches to a running job. Set `FORCE_PREPROCESSING = True` only to rebuild the split.
5. **Phases 4-6:** writes `code/train.py` and launches training. Training is skipped when a matching model already exists (`RUN_TRAINING = False`). Set `FORCE_TRAINING = True` to retrain.
6. **Phase 7:** scores the test set locally from the saved model, then runs the metrics, evaluation charts, statistical analysis (patient-level bootstrap), Grad-CAM, false-positive label analysis and view/device analysis. Test predictions are cached so inference is not repeated.
7. **Phase 8:** deletes any endpoint, endpoint configuration and model and verifies that none remain.
8. Re-run the notebook from the top (**Restart and Run All**) and save it with its outputs before sharing.

The first full run downloads the dataset from Hugging Face and needs several hours and enough S3 space for the raw archives; later runs reuse cached results.

## Figures in `images/`

| File | Content |
|---|---|
| `eda_overview.png` | Prevalence, age, view position and images per patient |
| `training_curves.png` | Loss, validation AP and validation AUC per epoch |
| `pr_curve_test.png` | Test precision-recall curve |
| `evaluation_overview.png` | ROC, score distributions, confusion matrix, threshold sweep |
| `bootstrap_distributions.png` | Bootstrap distribution of each metric with reference lines |
| `model_vs_baseline.png` | Paired differences between the image model and the metadata baseline |
| `subgroup_performance.png` | AUC and AP by view position and sex |
| `false_positive_labels.png` | NIH labels among false positives and false positives per patient |
| `view_position_summary.png` | AP versus PA false-positive rate, mean score and AUC |
| `gradcam_positives.png`, `gradcam_random_negatives.png`, `gradcam_top_false_positives.png` | Grad-CAM montages |
| `gradcam_enrichment_boxplot.png` | Grad-CAM lung and border enrichment statistics |

## Tables in `csv/`

| File | Content |
|---|---|
| `eda_split_summary.csv` | Split sizes, prevalence and demographics |
| `training_history.csv` | Per-epoch training and validation metrics |
| `test_metrics_point_estimates.csv`, `test_metrics_with_ci.csv` | Test metrics, with bootstrap intervals |
| `threshold_sweep.csv` | Precision, recall and F1 by threshold |
| `model_vs_chance.csv`, `model_vs_baseline.csv` | Significance results against chance and against the baseline |
| `subgroup_ci.csv`, `subgroup_patient_gender.csv`, `subgroup_view_position.csv` | Subgroup performance |
| `gradcam_heat_metrics.csv`, `gradcam_stat_tests.csv` | Grad-CAM heat statistics and tests |
| `fp_label_frequency.csv` | NIH label frequency among false positives versus all negatives |
| `view_position_summary.csv`, `device_proxy_summary.csv`, `device_annotation_template.csv` | View and device analysis; template for manual device labelling |

## References

- Wang, X. et al. (2017). *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks.* CVPR.
- Rajpurkar, P. et al. (2017). *CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning.* arXiv:1711.05225.
- Simonyan, K. and Zisserman, A. (2015). *Very Deep Convolutional Networks for Large-Scale Image Recognition.* ICLR.
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.* ICCV.
- Saito, T. and Rehmsmeier, M. (2015). *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets.* PLoS ONE.
