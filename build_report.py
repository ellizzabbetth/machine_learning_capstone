"""Builds project_report.pdf from the notebook's saved figures and tables.

Usage:  python build_report.py --root . --out project_report.pdf
Needs:  <root>/images/*.png and <root>/csv/*.csv written by capstone_final.ipynb (Run All), plus reportlab, pillow, pandas, scipy.
The Grad-CAM and false-positive numbers are computed from the CSVs, so they always match the notebook run.
"""
import argparse, os, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Image, Table,
                                TableStyle, KeepTogether)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image as PILImage

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".", help="folder that contains images/ and csv/")
ap.add_argument("--out", default="project_report.pdf")
args = ap.parse_args()
ROOT = Path(args.root)
IMG_DIR, CSV_DIR = ROOT / "images", ROOT / "csv"

REQ_IMG = ["eda_overview.png", "training_curves.png", "evaluation_overview.png", "subgroup_performance.png",
           "false_positive_labels.png", "gradcam_enrichment_boxplot.png", "model_vs_baseline.png",
           "bootstrap_distributions.png", "gradcam_positives.png"]
REQ_CSV = ["gradcam_heat_metrics.csv", "fp_vs_tn_stats.csv", "fp_label_frequency.csv"]
missing = [f"images/{f}" for f in REQ_IMG if not (IMG_DIR / f).exists()] + [f"csv/{f}" for f in REQ_CSV if not (CSV_DIR / f).exists()]
if missing:
    sys.exit("Missing files (run capstone_final.ipynb top to bottom first and copy images/ and csv/ here):\n  " + "\n  ".join(missing))

# ---------- fonts (DejaVu if available, else built-in Helvetica) ----------
FONT, FONT_B, FONT_I, FONT_BI = "Helvetica", "Helvetica-Bold", "Helvetica-Oblique", "Helvetica-BoldOblique"
for d in ["/usr/share/fonts/truetype/dejavu/", "/Library/Fonts/", "C:/Windows/Fonts/", str(Path.home() / ".fonts") + "/"]:
    if os.path.exists(d + "DejaVuSans.ttf") and os.path.exists(d + "DejaVuSans-Bold.ttf") and os.path.exists(d + "DejaVuSans-Oblique.ttf"):
        pdfmetrics.registerFont(TTFont("DV", d + "DejaVuSans.ttf")); pdfmetrics.registerFont(TTFont("DV-B", d + "DejaVuSans-Bold.ttf"))
        pdfmetrics.registerFont(TTFont("DV-I", d + "DejaVuSans-Oblique.ttf"))
        bi = d + "DejaVuSans-BoldOblique.ttf"
        pdfmetrics.registerFont(TTFont("DV-BI", bi if os.path.exists(bi) else d + "DejaVuSans-Bold.ttf"))
        pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")
        FONT, FONT_B, FONT_I, FONT_BI = "DV", "DV-B", "DV-I", "DV-BI"
        break

FIG = str(IMG_DIR) + "/"
TMP = tempfile.mkdtemp()
W = 6.7 * inch
NAVY = colors.HexColor("#1F3A5F")

# ---------- numbers computed from the notebook's CSVs ----------
heat = pd.read_csv(CSV_DIR / "gradcam_heat_metrics.csv")
heat["patient"] = heat["Image Index"].str[:8]
GORD = ["true positives", "false negatives (random sample)", "random true negatives", "top false positives"]
assert set(GORD) == set(heat["group"].unique()), "gradcam_heat_metrics.csv has the old group names: re-run the Grad-CAM cell"
gc = (heat.groupby("group").agg(images=("Image Index", "size"), patients=("patient", "nunique"),
      valid=("lung_enrichment", lambda x: int(x.notna().sum())), lung=("lung_enrichment", "mean"),
      border=("border_enrichment", "mean")).reindex(GORD))
TPh, FNh, TNh, FPh = (heat[heat.group == g] for g in GORD)
def v(f, m): return f[m].dropna()
p_tp_uniform = stats.wilcoxon(v(TPh, "lung_enrichment") - 1).pvalue
p_tp_tn = stats.mannwhitneyu(v(TPh, "lung_enrichment"), v(TNh, "lung_enrichment")).pvalue
p_fp_tn = stats.mannwhitneyu(v(FPh, "lung_enrichment"), v(TNh, "lung_enrichment")).pvalue
p_fp_uniform = stats.wilcoxon(v(FPh, "lung_enrichment") - 1).pvalue
n_invalid = int(gc["images"].sum() - gc["valid"].sum())
tp_mean = float(gc.loc["true positives", "lung"])
if p_tp_uniform < 0.05 and tp_mean > 1:
    GC_READING = "the heat is significantly concentrated inside the lung mask"
elif p_tp_uniform < 0.05:
    GC_READING = "the heat is significantly less concentrated in the lung mask than uniform heat"
else:
    GC_READING = "there is no evidence that the heat is concentrated in the lungs (it cannot be distinguished from uniform heat)"
fpp = FPh["patient"].value_counts()
fs = pd.read_csv(CSV_DIR / "fp_vs_tn_stats.csv").iloc[0]
cmp_ = pd.read_csv(CSV_DIR / "fp_label_frequency.csv", index_col=0)
def lab(name, col): return float(cmp_.loc[name, col]) if name in cmp_.index else float("nan")

body = ParagraphStyle("body", fontName=FONT, fontSize=9.4, leading=13.2, alignment=TA_JUSTIFY, spaceAfter=6)
h1 = ParagraphStyle("h1", fontName=FONT_B, fontSize=15, leading=19, textColor=NAVY, spaceBefore=10, spaceAfter=6)
h2 = ParagraphStyle("h2", fontName=FONT_B, fontSize=11.2, leading=14, textColor=NAVY, spaceBefore=8, spaceAfter=4)
h3 = ParagraphStyle("h3", fontName=FONT_B, fontSize=9.6, leading=12.5, spaceBefore=4, spaceAfter=2)
cap = ParagraphStyle("cap", fontName=FONT_I, fontSize=8, leading=10.5, alignment=TA_CENTER, textColor=colors.HexColor("#333333"), spaceAfter=8)
bul = ParagraphStyle("bul", parent=body, leftIndent=14, bulletIndent=4, spaceAfter=2.5)
cell = ParagraphStyle("cell", fontName=FONT, fontSize=8.2, leading=10.4, alignment=TA_LEFT)
cellb = ParagraphStyle("cellb", parent=cell, fontName=FONT_B)
title = ParagraphStyle("title", fontName=FONT_B, fontSize=21, leading=26, textColor=NAVY, alignment=TA_CENTER, spaceAfter=6)
sub = ParagraphStyle("sub", fontName=FONT, fontSize=11, leading=15, alignment=TA_CENTER, textColor=colors.HexColor("#444444"), spaceAfter=3)

S = []
def P(t): S.append(Paragraph(t, body))
def H1(t): S.append(Paragraph(t, h1))
def H2(t): S.append(Paragraph(t, h2))
def H3(t): S.append(Paragraph(t, h3))
def B(items):
    for t in items: S.append(Paragraph(t, bul, bulletText="•"))
    S.append(Spacer(1, 3))
def FIGURE(name, caption, width=W):
    path = FIG + name
    im = PILImage.open(path); w, h = im.size
    if w > 2000:
        im = im.convert("RGB").resize((2000, int(h * 2000 / w))); path = os.path.join(TMP, name); im.save(path); w, h = im.size
    S.append(KeepTogether([Image(path, width=width, height=width * h / w), Paragraph(caption, cap)]))
def TABLE(rows, widths, header=True, align_right_from=None, zebra=True):
    data = []
    for r, row in enumerate(rows):
        data.append([Paragraph(str(c), cellb if (header and r == 0) else cell) for c in row])
    t = Table(data, colWidths=[w * inch for w in widths], repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if header: st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E3EAF3"))]
    if zebra:
        for r in range(2, len(rows), 2): st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#F7F8FA")))
    t.setStyle(TableStyle(st)); S.append(t); S.append(Spacer(1, 8))

# ============================ TITLE ============================
S.append(Spacer(1, 4))
S.append(Paragraph("Pneumonia Detection from Chest X-Rays with Deep Transfer Learning", title))
S.append(Paragraph("Machine Learning Engineer Capstone Project Report", sub))
S.append(Paragraph("NIH ChestX-ray14 &nbsp;|&nbsp; VGG16 transfer learning &nbsp;|&nbsp; Amazon SageMaker", sub))
S.append(Spacer(1, 10))

# ============================ I. DEFINITION ============================
H1("I. Definition")
H2("Project Overview")
P("Pneumonia is an infection that fills parts of the lungs with fluid or pus. It is a leading cause of hospitalization "
  "worldwide, and treatment works best when it starts early. A chest X-ray is usually one of the first tests ordered when "
  "pneumonia is suspected, but each image must be read by a trained radiologist, and radiologists are scarce and "
  "overloaded in many places. A computer system that flags X-rays likely to show pneumonia could help decide which images "
  "are read first (triage) or provide a second opinion. This project builds and evaluates such a system: a deep neural "
  "network that looks at one frontal chest X-ray and outputs the probability that the image carries a pneumonia label. It "
  "is designed as a <b>decision-support aid</b>, not a replacement for a radiologist.")
P("The project is inspired by CheXNet (Rajpurkar et al., 2017), which trained a 121-layer DenseNet on the NIH ChestX-ray14 "
  "dataset and compared pneumonia detection with practicing radiologists, reporting a radiologist F1 score of 0.387 on its "
  "own test set. Here the same general idea is implemented as an end-to-end cloud workflow on Amazon SageMaker: data "
  "ingestion, patient-level splitting, training, held-out testing, statistical analysis, interpretability and cleanup.")
P("<b>Data.</b> ChestX-ray14 (Wang et al., 2017) contains 112,120 frontal chest X-rays from roughly 30,000 patients, released "
  "by the NIH Clinical Center. Each image has up to 14 thoracic finding labels plus metadata (patient ID, age, sex, view "
  "position AP or PA). Labels were produced by text-mining the radiology reports rather than by re-reading the image, so "
  "they are noisy. The target here is binary: <i>label = 1</i> if \"Pneumonia\" appears in the finding labels, otherwise 0. "
  "Images and metadata were obtained from a pinned commit of the Hugging Face mirror <i>alkzar90/NIH-Chest-X-ray-dataset</i>.")

H2("Problem Statement")
P("<b>Problem.</b> Given a single frontal chest X-ray resized to 224 x 224 pixels, predict whether it carries the NIH "
  "Pneumonia label and output a probability that can be thresholded for triage. The problem is hard for four reasons: "
  "(1) only about 1 in 75 images is positive; (2) the labels are noisy and pneumonia looks similar to other findings such as "
  "infiltration and effusion; (3) confounders such as AP (portable) versus PA view or visible devices can give the model "
  "shortcuts that are not pneumonia; and (4) the test set has only 209 positives, so every estimate is uncertain.")
P("<b>Strategy.</b> (1) Split by patient so that no patient appears in more than one split, keeping natural prevalence in "
  "validation and test. (2) Use transfer learning from an ImageNet-pretrained VGG16, trained in two stages (classifier head "
  "first, then the last convolutional block at a much smaller learning rate). (3) Counter the imbalance with per-epoch "
  "negative resampling and a matched loss weight. (4) Select the epoch and decision threshold on the validation set only and "
  "touch the test set once. (5) Evaluate with imbalance-aware metrics, compare against explicit benchmarks, quantify "
  "uncertainty with patient-level bootstrap confidence intervals, and inspect failures with Grad-CAM and label analysis. "
  "<b>Expected solution:</b> a model clearly better than chance on unseen patients, ideally approaching the radiologist F1 of "
  "0.387. Because labels are noisy and images are downsized, a result well below that level was considered plausible.")

H2("Metrics")
P("Because only about 1.3% of images are positive, accuracy is misleading: predicting \"no pneumonia\" for everything "
  "scores about 98.7% accuracy while detecting nothing. The metrics below were chosen for that reason.")
TABLE([["Metric", "What it measures", "Why it is used"],
       ["Average Precision (AP)", "Area under the precision-recall curve; ranking quality focused on the positive class",
        "<b>Primary metric.</b> Sensitive to the rare class; its no-skill value equals the prevalence (about 0.013), so lift over chance is easy to read. Also the early-stopping metric."],
       ["ROC-AUC", "Chance that a random positive is scored above a random negative", "Threshold-free and widely reported (including by CheXNet). Can look optimistic under imbalance, so it is secondary."],
       ["Recall", "Share of true pneumonia cases flagged", "For screening, missing a real case is the costly error."],
       ["Precision", "Share of flagged images that are truly positive", "Controls review workload; at 1.3% prevalence it is low even for decent models."],
       ["F1 score", "Harmonic mean of precision and recall at one threshold", "The CheXNet radiologist benchmark is reported as F1."],
       ["Confusion matrix", "TP, FP, FN, TN counts", "Makes the operational trade-off concrete."]],
      [1.35, 2.2, 3.15])
P("The decision threshold is the cutoff maximizing F1 on the <b>validation</b> set (0.6722 in the final run) and is frozen "
  "before the test set is scored. The number 0.387 is CheXNet's F1 <i>score</i>, not a probability threshold, and is never "
  "used as a cutoff. Precision and F1 depend on prevalence, so natural-prevalence results are primary and balanced (1:1) "
  "subsets are reported only as clearly labelled secondary results. All headline metrics carry 95% confidence intervals from "
  "a patient-level bootstrap (Efron and Tibshirani, 1993), which resamples whole patients because images from one patient "
  "are correlated. The preference for precision-recall measures on imbalanced data follows Saito and Rehmsmeier (2015).")

# ============================ II. ANALYSIS ============================
H1("II. Analysis")
H2("Data Exploration")
P("The processed data were split by patient (22,000 / 4,405 / 4,400 patients) so that no patient appears in more than one "
  "split. Natural prevalence is kept in validation and test. The three manifests were explored for size, prevalence, "
  "demographics, view position, missing values and impossible values.")
TABLE([["Split", "Images", "Patients", "Positives", "Prevalence", "Mean age", "% male", "% AP view"],
       ["Train", "80,629", "22,000", "1,047", "1.30%", "46.7", "56.1%", "40.6%"],
       ["Validation", "15,717", "4,405", "175", "1.11%", "46.5", "58.3%", "39.6%"],
       ["Test", "15,774", "4,400", "209", "1.32%", "46.6", "56.5%", "37.1%"]],
      [1.0, 0.8, 0.8, 0.8, 0.85, 0.8, 0.7, 0.95])
P("<b>Findings.</b> (1) The classes are severely imbalanced and the splits stay close to the natural rate (1.11% to 1.32%); the "
  "small validation prevalence means validation metrics are noisy. (2) The splits are demographically similar in age, sex "
  "and AP share, so a result on one split is not explained by a different population. (3) Age separates the classes poorly: "
  "the two age distributions overlap almost completely. (4) <b>View position is informative about the label.</b> About 40% of "
  "negative films are AP, compared with roughly 56% of positive films; in the test set pneumonia prevalence is 1.75% on AP "
  "films (102 of 5,844) versus 1.08% on PA films (107 of 9,930). AP films are usually portable films of sicker patients, so a "
  "model can partly learn the view instead of the disease (a confounding risk noted for chest X-ray models by Zech et al., "
  "2018). (5) Patients contribute very different numbers of films (median 1, maximum 184), so splitting by image would leak "
  "patients across train and test. (6) There are no missing values and no impossible ages. (7) Label noise cannot be seen in "
  "these tables; it is examined later through false-positive labels.")
P("<b>Characteristics that had to be addressed.</b> Imbalance (resampling, loss weight, AP as primary metric); repeat films "
  "(patient-level split and bootstrap); AP/PA confounding (per-view reporting); noisy labels (acknowledged as a ceiling and "
  "analysed).")

H2("Exploratory Visualization")
FIGURE("eda_overview.png", "Figure 1. Exploratory overview of the processed splits. Top left: pneumonia prevalence per split (blue = train, "
       "green = validation, red = test) with positive counts. Top right: age distribution by label (blue = no pneumonia, orange = "
       "pneumonia; overlap appears brown). Bottom left: share of AP (purple) and PA (tan) films within each label group. Bottom "
       "right: images per patient on a log axis.", width=5.7 * inch)
P("The figure summarizes the three properties that drive the design. The top-left panel shows that every split has roughly 1% "
  "positives. The top-right panel shows that age is nearly uninformative. The bottom-left panel shows that positives are "
  "over-represented among AP films, which motivates reporting results per view. The bottom-right panel shows a long right "
  "tail of patients with many repeat films, which motivates the patient-level split and patient-level bootstrap.")

H2("Algorithms and Techniques")
B(["<b>Transfer learning with VGG16.</b> With about 1,000 training positives, training a deep network from scratch is not "
   "realistic. A VGG16 pre-trained on ImageNet (Simonyan and Zisserman, 2015) already encodes edges, textures and shapes. "
   "VGG16 was chosen for its simplicity and stability when fine-tuning with few positives; DenseNet121 (the CheXNet backbone) "
   "and ResNet50 are implemented in the training script but were not trained for the final comparison. Grayscale films are "
   "replicated to three channels, and the final layer is replaced by dropout (0.5) and a single logit.",
   "<b>Two-stage fine-tuning.</b> Stage 1 (10 epochs) trains only the new head at lr 1e-3 with the backbone frozen. Stage 2 "
   "(10 epochs) also unfreezes the last convolutional block (<i>features[24:]</i>) at lr 1e-5. This protects pre-trained "
   "features while adapting the most task-specific layers.",
   "<b>Imbalance handling.</b> Each epoch uses all positives and 10 randomly drawn negatives per positive, with a "
   "<i>pos_weight</i> in the binary cross-entropy loss that matches the epoch ratio. Resampling speeds up training and the "
   "weight keeps the loss balanced; validation and test keep natural prevalence.",
   "<b>Optimization and stopping.</b> AdamW (Loshchilov and Hutter, 2019), weight decay 1e-4, batch size 32, early stopping on "
   "validation AP with patience 6. Augmentation: horizontal flip (p = 0.5), rotation up to 10 degrees, 5% translation and "
   "0.95 to 1.05 scaling.",
   "<b>Interpretability.</b> Grad-CAM (Selvaraju et al., 2017) heat maps on the last convolutional layer show where the "
   "network looks; an approximate two-ellipse lung mask turns this into a measurable enrichment statistic.",
   "<b>Statistics.</b> Patient-level bootstrap confidence intervals, paired bootstrap differences against a baseline, and "
   "non-parametric tests (Mann-Whitney, Wilcoxon, Fisher) for small groups."])

H2("Benchmark")
TABLE([["Tier", "Benchmark", "Value", "Purpose"],
       ["1", "No-skill (random scores)", "AP = prevalence = 0.0132; AUC = 0.50", "Minimum bar"],
       ["2", "Metadata-only logistic regression (age, sex, view position)", "Test AP 0.0174; AUC 0.568", "How much a model scores from shortcuts alone"],
       ["3", "CheXNet radiologist F1 (Rajpurkar et al., 2017)", "F1 = 0.387", "Contextual human-level reference"]],
      [0.45, 2.75, 2.0, 1.5])
P("Tier 3 was measured on a smaller, radiologist-adjudicated test set, whereas this project is scored against public "
  "NLP-mined labels at natural prevalence on a different patient split, so the two F1 values are not directly comparable. "
  "Success criteria were set before test results were seen: <b>minimum</b> = AP and AUC significantly above chance; "
  "<b>adequate</b> = significantly better than the metadata baseline; <b>stretch</b> = natural-prevalence F1 of at least 0.387.")

# ============================ III. METHODOLOGY ============================
H1("III. Methodology")
H2("Data Preprocessing")
B(["<b>Ingestion.</b> Archives are streamed from the pinned Hugging Face commit into Amazon S3 (raw archives are size-checked and "
   "never re-downloaded). Metadata come from <i>Data_Entry_2017_v2020.csv</i> (112,120 rows).",
   "<b>Labels.</b> Binary label: Pneumonia present in <i>Finding Labels</i>.",
   "<b>Splitting.</b> <i>StratifiedGroupKFold</i> with the patient as the group and the label as the stratum, giving zero patient "
   "leakage and preserving prevalence. A guard rejects any split whose test set has fewer than 150 positives (this one has 209).",
   "<b>Image processing.</b> A SageMaker Processing job (ml.c5.4xlarge) converts every image to 224 x 224 grayscale PNG and "
   "writes a manifest per split. At training time images are replicated to three channels and normalized with ImageNet "
   "statistics (mean 0.485, 0.456, 0.406; std 0.229, 0.224, 0.225).",
   "<b>Training-only steps.</b> Augmentation and negative resampling are applied to training data only."])
P("No imputation or outlier removal was necessary: the exploration found no missing values and no impossible ages, and this "
  "was verified in code rather than assumed.")

H2("Implementation")
P("Training ran as a SageMaker PyTorch job (framework 2.1, Python 3.10, ml.g4dn.xlarge GPU) lasting about 8,400 seconds. "
  "The notebook records every setting and S3 location in a state file, skips preprocessing or training when a matching "
  "result already exists (the training job is identified by a hash of the data signature and code), and caches test "
  "predictions so that 15,774 inference calls are never repeated. Test inference runs locally from the saved model artifact "
  "instead of through a hosted endpoint, and a final cleanup phase deletes and verifies the absence of endpoints, endpoint "
  "configurations and models.")
H3("Complications encountered")
TABLE([["Complication", "Resolution"],
       ["Limited notebook disk space; the dataset is large", "Download in pieces to S3, remove locally, and run preprocessing as a Processing job."],
       ["Restarts and dropped connections; jobs outlive the kernel", "State saved to a persistent file; cells are safe to re-run and re-attach to running jobs."],
       ["Costly repeat runs", "Hash-based reuse of the trained model; cached test predictions."],
       ["Endpoint timeouts and billing risk", "Local inference from the model artifact; explicit endpoint cleanup and verification."],
       ["Very few positives", "Negative resampling with matched loss weight, two-stage fine-tuning, early stopping on AP."],
       ["<b>Analysis error 1:</b> the first evaluation used 0.387 (an F1 score) as a probability cutoff and compared a 1:1 subset to CheXNet",
        "Corrected: the threshold comes only from validation (0.6722); natural prevalence is primary; the 1:1 subset is labelled inflated."],
       ["<b>Analysis error 2:</b> the first device-proxy cutoff (75th percentile of a score that is 0 for most films) flagged every film",
        "The proxy is now \"any saturated pixels\" and is documented as unvalidated."],
       ["<b>Analysis error 3 (found in review):</b> the Grad-CAM \"positives\" group was a random sample of all label-1 images, so most were false negatives; and the false-positive label comparison used all label-0 images, which still contained the false positives",
        "Corrected: Grad-CAM now uses the 20 actual true positives (plus separate false-negative and true-negative samples), and false positives are compared only with true negatives (label 0 and score below the threshold), so the groups never overlap."],
       ["No lung-segmentation model for Grad-CAM statistics", "A two-ellipse lung mask is used; results are treated as qualitative."]],
      [3.1, 3.6])

H2("Refinement")
P("The solution was developed in three steps, each judged on validation AP, the early-stopping metric. Test scores were "
  "computed only for the baseline and the final model, so the held-out test set was not used to choose between steps.")
TABLE([["Step", "Solution", "Val AP", "Val AUC", "Test AP", "Test AUC"],
       ["1. Initial", "Logistic regression on age, sex, view position", "n/a", "n/a", "0.0174", "0.568"],
       ["2. Intermediate", "VGG16, frozen backbone, head only (best epoch 5)", "0.0229", "0.648", "not scored", "not scored"],
       ["3. Final", "VGG16, last conv block fine-tuned (best epoch 16)", "0.0272", "0.655", "0.0278", "0.665"]],
      [1.05, 3.0, 0.65, 0.65, 0.7, 0.65])
FIGURE("training_curves.png", "Figure 2. Training history. Left: training loss (weighted) and validation loss. Middle: validation Average "
       "Precision against the no-skill level (dashed). Right: validation ROC-AUC against chance (dashed). The dotted vertical line marks "
       "the start of fine-tuning; the gold line marks the selected epoch 16.")
B(["<b>Baseline to image model:</b> metadata alone is close to chance (test AUC 0.568); the final model improves AUC by 0.097 "
   "and AP by 0.010 (intervals in Section IV).",
   "<b>Head only to fine-tuning:</b> best validation AP rose from 0.0229 to 0.0272 and AUC from 0.648 to 0.655. With only 175 "
   "validation positives this is a modest rather than firm gain.",
   "<b>Early stopping mattered:</b> validation AP peaked at epoch 16 and fell to 0.0229 by epoch 20 while the training loss "
   "kept dropping (1.13 to 1.11), a sign that the model began fitting label noise.",
   "<b>Validation and test agree:</b> test AP (0.0278) is almost identical to best validation AP (0.0272), so choosing the "
   "epoch and threshold on validation did not overfit it.",
   "<b>Not tried:</b> DenseNet121, higher input resolution, unfreezing more layers earlier with a learning-rate schedule, view-specific "
   "thresholds and multiple seeds, because of the compute budget."])

# ============================ IV. RESULTS ============================
H1("IV. Results")
H2("Model Evaluation and Validation")
P("The final model is VGG16 fine-tuned as described above (best epoch 16, validation AP 0.0272, threshold 0.6722). Results on "
  "the held-out test set (15,774 images, 4,400 patients, 209 positives) at natural prevalence are given with 95% "
  "patient-level bootstrap intervals (2,000 resamples).")
TABLE([["Metric", "Estimate", "95% CI", "Reference"],
       ["ROC-AUC", "0.6647", "0.6239 to 0.7050", "chance 0.50"],
       ["Average Precision", "0.0278", "0.0213 to 0.0391", "no-skill 0.0132 (lift 2.1x)"],
       ["Recall @ 0.6722", "0.0957", "0.0545 to 0.1422", "-"],
       ["Precision @ 0.6722", "0.0362", "0.0216 to 0.0519", "-"],
       ["F1 @ 0.6722", "0.0525", "0.0317 to 0.0719", "CheXNet radiologists 0.387"]],
      [1.7, 1.1, 1.7, 2.2])
P("At the validation threshold the confusion matrix is TP = 20, FP = 533, FN = 189, TN = 15,032: the model flags 553 images "
  "to catch 20 of 209 cases (about 28 flagged images per true case). If the threshold is lowered to 0.387, recall rises to "
  "74.6% but 8,599 false positives appear (55% of the test set; precision 1.8%), which is unusable for triage.")
FIGURE("evaluation_overview.png", "Figure 3. Test evaluation. Top left: ROC curve with the operating point. Top right: score distributions "
       "(heavy overlap means weak separation). Bottom left: confusion matrix at the validation threshold. Bottom right: threshold "
       "sweep; the dotted line at 0.387 marks CheXNet's F1 value, which is not a valid probability cutoff.", width=5.4 * inch)
H3("Robustness")
FIGURE("subgroup_performance.png", "Figure 4. ROC-AUC (left) and Average Precision (right) by view position and sex, with 95% patient-level "
       "intervals; gray ticks mark each subgroup's no-skill AP.", width=6.1 * inch)
B(["<b>By view.</b> AUC is 0.687 (95% CI 0.630 to 0.742) on AP films and 0.629 (0.573 to 0.684) on PA films. At the chosen "
   "threshold the false-positive rate is 8.5% on AP versus 0.5% on PA films (difference CI 0.056 to 0.110), and recall on PA "
   "films is 0 of 107. Discrimination within each view stays above chance, but one threshold treats the views very "
   "differently.",
   "<b>By sex.</b> AUC is 0.658 for female and 0.670 for male patients; the intervals overlap widely, so no difference is shown.",
   "<b>Device proxy.</b> Only 379 films (2.4%) are flagged as device-like and they hold 3 positives. The false-positive-rate "
   "difference has CI -0.030 to 0.009, giving no evidence of a device shortcut; the proxy is unvalidated, and the 0.926 AUC "
   "in that tiny group should be ignored.",
   f"<b>Error analysis.</b> The {int(fs.n_fp)} false positives are compared with the {int(fs.n_tn):,} true negatives (label 0 and score below the "
   f"threshold), so the two groups never overlap. Look-alike labels (Effusion, Infiltration, Atelectasis) occur in {fs.fp_lookalike_pct:.1f}% of false "
   f"positives versus {fs.tn_lookalike_pct:.1f}% of true negatives (odds ratio {fs.odds_ratio:.2f}; patient-clustered bootstrap 95% CI for the "
   f"difference {fs.diff_lo:.3f} to {fs.diff_hi:.3f}), with Infiltration {lab('Infiltration', 'FP_%'):.1f}% vs {lab('Infiltration', 'TN_%'):.1f}%, "
   f"Consolidation {lab('Consolidation', 'FP_%'):.1f}% vs {lab('Consolidation', 'TN_%'):.1f}% and Edema {lab('Edema', 'FP_%'):.1f}% vs "
   f"{lab('Edema', 'TN_%'):.1f}%. {fs.fp_nofinding_pct:.1f}% of false positives carry \"No Finding\" (versus {fs.tn_nofinding_pct:.1f}% of true "
   f"negatives). The false positives come from {int(fs.n_fp_patients)} patients; the five most frequent contribute {fs.top5_share:.0%}."])
FIGURE("false_positive_labels.png", "Figure 5. False-positive analysis. Left: frequency of NIH labels among false positives versus true negatives (mutually exclusive groups). "
       "Right: false-positive images per patient (top 10 patients).", width=6.1 * inch)
H3("Interpretability")
P(f"Grad-CAM was computed for four mutually exclusive groups at the validation threshold: the 20 true positives (the only images the model "
  f"flagged correctly), a random sample of 20 false negatives, 20 random true negatives and the 20 highest-scoring false positives. The "
  f"approximate lung mask covers 29.6% of the image. <i>Lung enrichment</i> is the share of heat inside the mask divided by the mask's share of "
  f"the image (1.0 = uniform). Mean lung enrichment is {gc.loc['true positives', 'lung']:.2f} for true positives, "
  f"{gc.loc['false negatives (random sample)', 'lung']:.2f} for false negatives, {gc.loc['random true negatives', 'lung']:.2f} for random true "
  f"negatives and {gc.loc['top false positives', 'lung']:.2f} for the top false positives. For the true positives, "
  f"{GC_READING} (Wilcoxon p = {p_tp_uniform:.3f}); compared with random true negatives the difference has "
  f"Mann-Whitney p = {p_tp_tn:.3f}. The top false positives differ from random true negatives with p = {p_fp_tn:.3f} but come from only "
  f"{int(gc.loc['top false positives', 'patients'])} distinct patients (patient {fpp.index[0]} contributes {int(fpp.iloc[0])} of 20 images), so they "
  f"are not independent. " + (f"{n_invalid} image(s) produced an all-zero CAM and are excluded from the tests (valid maps per group: "
  f"{', '.join(str(int(x)) for x in gc['valid'])}). " if n_invalid else "") + "Because the mask is a rough two-ellipse approximation and each group "
  "has only 20 images, this is qualitative evidence only.")
FIGURE("gradcam_enrichment_boxplot.png", "Figure 6. Grad-CAM statistics for the four groups (n = valid maps). Left and middle: heat enrichment inside the lung mask and in the "
       "outer border (dashed line = uniform). Right: patients contributing to the top-20 false positives.", width=6.6 * inch)

H2("Justification")
P("<b>Against chance (Tier 1).</b> The final model is significantly above chance: AP minus prevalence = 0.0146 (95% CI 0.0093 to "
  "0.0253; one-sided p = 0.0005) and AUC minus 0.5 = 0.165 (CI 0.124 to 0.205; p = 0.0005). The minimum criterion is met.")
P("<b>Against the metadata baseline (Tier 2).</b> The paired bootstrap shows the image model is significantly better on every "
  "metric, so the adequate criterion is met.")
TABLE([["Metric", "Baseline", "Image model", "Difference", "95% CI of difference", "One-sided p"],
       ["ROC-AUC", "0.5678", "0.6647", "0.0969", "0.0513 to 0.1401", "0.0005"],
       ["Average Precision", "0.0174", "0.0278", "0.0104", "0.0038 to 0.0200", "0.0010"],
       ["F1", "0.0299", "0.0525", "0.0226", "0.0029 to 0.0435", "0.0135"]],
      [1.4, 0.8, 1.0, 0.9, 1.7, 0.9])
FIGURE("model_vs_baseline.png", "Figure 7. Paired bootstrap differences between the image model and the metadata baseline for AUC and AP "
       "(gold band = 95% CI, red line = no difference), and test AUC with intervals for both models.", width=6.6 * inch)
P("<b>Against CheXNet (Tier 3).</b> At natural prevalence the model's F1 is 0.0525 (CI 0.0317 to 0.0719), an order of magnitude "
  "below 0.387; the whole interval lies below the reference. A balanced 1:1 subset (209 positives, 209 negatives) at the "
  "validation threshold gives precision 0.83 and F1 0.17 even though recall is only 0.096: removing 98.7% of negatives "
  "inflates precision, so this subset says nothing about real-world performance. The stretch criterion is <b>not</b> met, and "
  "although the test sets and labels differ, the gap is far too large to attribute to those differences alone.")
FIGURE("bootstrap_distributions.png", "Figure 8. Bootstrap distributions (2,000 patient-level resamples) of each metric with 95% intervals "
       "(gold), point estimates (black) and reference lines (red).", width=6.2 * inch)
P("<b>Is the problem solved?</b> No. The model learns a modest but statistically real signal (about twice chance AP, AUC 0.665) "
  "and beats a metadata-only baseline, but it does not approach radiologist-level F1, part of what it learns is plausibly the "
  "view position, the Grad-CAM evidence is qualitative and limited (rough lung mask, only 20 true positives), and at either operating point it is unsuitable "
  "for autonomous diagnosis or triage.")

# ============================ V. CONCLUSION ============================
H1("V. Conclusion")
H2("Free-Form Visualization")
P(f"Figure 9 shows Grad-CAM overlays for the 20 true positives, the only images the model flagged correctly at the chosen threshold. The dashed "
  f"ellipses mark the approximate lung mask and warmer colours mean stronger model evidence. Read together with the statistics above: "
  f"for the true positives, {GC_READING}. Whatever the pattern, the overlays show where the network's gradient evidence falls and should not be read as clinical reasoning.")
FIGURE("gradcam_positives.png", "Figure 9. Grad-CAM for the 20 true positives (title = image ID, true label l, predicted probability p). Dashed "
       "white ellipses = approximate lung mask; warmer colours = stronger model evidence.", width=5.0 * inch)
H2("Reflection")
P("The workflow was: define a rare-event detection problem on public chest X-rays; split by patient; fine-tune an ImageNet "
  "VGG16 in two stages with resampling and a weighted loss; select epoch and threshold on validation; evaluate once on the "
  "test set with patient-level bootstrap intervals; and examine errors by view, sex, labels, devices and Grad-CAM. The "
  "most useful steps were the patient-level split and bootstrap, which keep the estimates honest, and the insistence on "
  "natural-prevalence metrics. The most instructive difficulty was evaluation rather than modelling: two of my own analysis "
  "steps (using an F1 score as a probability cutoff, and a degenerate device-proxy cutoff) produced misleading numbers until they "
  "were caught and corrected. The most interesting result is how much a single global threshold hides: the same model "
  "has an 8.5% false-positive rate on AP films and 0.5% on PA films.")
H2("Improvement")
B(["Train DenseNet121 (the CheXNet backbone) at higher resolution (320 to 512 pixels), unfreeze more layers earlier with a "
   "learning-rate schedule, and use several seeds.",
   "Calibrate or set thresholds separately for AP and PA films, or include the view as an explicit input, to address the "
   "confounder.",
   "Investigate calibration: almost no test predictions fall below about 0.38 and a sharp spike sits near that value (Figure 3), so the scores behave "
   "as rankings rather than probabilities.",
   "Use the other 13 findings as auxiliary training targets, which gives the network far more supervision than 1,047 positives.",
   "Re-label a sample of test images with radiologists to measure how much label noise limits the score, and validate the "
   "device proxy with the 40-image annotation template.",
   "Any clinical use would require prospective, external validation, an audit across age, sex and view, safeguards against "
   "automation bias, and regulatory review; the system should remain decision support with a clinician in the loop."])

H2("References")
refs = [
 "Efron, B. and Tibshirani, R. (1993). <i>An Introduction to the Bootstrap.</i> Chapman and Hall.",
 "Loshchilov, I. and Hutter, F. (2019). Decoupled Weight Decay Regularization. <i>ICLR</i>.",
 "Rajpurkar, P. et al. (2017). CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning. arXiv:1711.05225.",
 "Saito, T. and Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. <i>PLoS ONE</i> 10(3).",
 "Selvaraju, R. R. et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. <i>ICCV</i>.",
 "Simonyan, K. and Zisserman, A. (2015). Very Deep Convolutional Networks for Large-Scale Image Recognition. <i>ICLR</i>.",
 "Wang, X. et al. (2017). ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks. <i>CVPR</i>.",
 "Zech, J. R. et al. (2018). Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: a cross-sectional study. <i>PLoS Medicine</i> 15(11).",
]
for r in refs: S.append(Paragraph(r, ParagraphStyle("ref", parent=body, fontSize=8.6, leading=11.5, leftIndent=12, firstLineIndent=-12, spaceAfter=2.5, alignment=TA_LEFT)))

def footer(canvas, doc):
    canvas.saveState(); canvas.setFont(FONT, 8); canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(0.9 * inch, 0.55 * inch, "Pneumonia Detection from Chest X-Rays: Capstone Project Report")
    canvas.drawRightString(letter[0] - 0.9 * inch, 0.55 * inch, f"Page {doc.page}")
    canvas.restoreState()

doc = BaseDocTemplate(args.out, pagesize=letter, leftMargin=0.9 * inch, rightMargin=0.9 * inch,
                      topMargin=0.8 * inch, bottomMargin=0.85 * inch, title="Pneumonia Detection from Chest X-Rays: Capstone Project Report",
                      author="Capstone Project")
doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f")], onPage=footer)])
doc.build(S)
print("built")
