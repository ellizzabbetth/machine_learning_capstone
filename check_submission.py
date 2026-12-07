"""Checks a submission folder against the README before you submit.

Usage:  python check_submission.py [--root .]
"""
import argparse, json, sys
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--root", default="."); a = ap.parse_args(); R = Path(a.root)

TOP = ["capstone_final.ipynb", "README.md", "project_report.pdf", "build_report.py"]
CODE = ["code/preprocess.py", "code/train.py", "code/inference.py", "code/requirements.txt"]
IMAGES = ["eda_overview.png", "training_curves.png", "pr_curve_test.png", "evaluation_overview.png", "bootstrap_distributions.png",
          "model_vs_baseline.png", "subgroup_performance.png", "false_positive_labels.png", "view_position_summary.png",
          "gradcam_positives.png", "gradcam_false_negatives.png", "gradcam_random_negatives.png", "gradcam_top_false_positives.png",
          "gradcam_enrichment_boxplot.png"]
CSVS = ["eda_split_summary.csv", "training_history.csv", "test_metrics_point_estimates.csv", "test_metrics_with_ci.csv", "threshold_sweep.csv",
        "model_vs_chance.csv", "model_vs_baseline.csv", "subgroup_ci.csv", "subgroup_patient_gender.csv", "subgroup_view_position.csv",
        "gradcam_heat_metrics.csv", "gradcam_group_counts.csv", "gradcam_stat_tests.csv", "fp_label_frequency.csv", "fp_vs_tn_stats.csv",
        "view_position_summary.csv", "device_annotation_template.csv"]
OPTIONAL_CSV = ["device_proxy_summary.csv"]

problems = []
for f in TOP + CODE:
    if not (R / f).exists(): problems.append(f"missing file: {f}")
for f in IMAGES:
    if not (R / "images" / f).exists(): problems.append(f"missing figure: images/{f}")
for f in CSVS:
    if not (R / "csv" / f).exists(): problems.append(f"missing table: csv/{f}")
extra = sorted({p.name for p in (R / "csv").glob("*.csv")} - set(CSVS) - set(OPTIONAL_CSV)) if (R / "csv").exists() else []
extra_i = sorted({p.name for p in (R / "images").glob("*.png")} - set(IMAGES)) if (R / "images").exists() else []
if extra: print("Note: csv files not listed in the README:", extra)
if extra_i: print("Note: images not listed in the README:", extra_i)

nbp = R / "capstone_final.ipynb"
if nbp.exists():
    nb = json.loads(nbp.read_text()); cells = nb["cells"]
    text = "\n".join("".join(c["source"]) for c in cells)
    for stale in ['"positives (all available)"', "positives (all", "AllNeg", "all true negatives", "and at `0.387`", "RUN_TRAINING = False` to evaluate"]:
        if stale in text: problems.append(f"stale text in notebook: {stale!r}")
    for i, c in enumerate(cells):
        if c["cell_type"] != "code": continue
        s = "".join(c["source"])
        if ("plt.show" in s or "display(" in s or "print(" in s) and not c.get("outputs"):
            problems.append(f"code cell {i} has no saved output ({s.strip().splitlines()[0][:50]!r}): run all cells and save")
        if any(o.get("output_type") == "error" for o in c.get("outputs", [])):
            problems.append(f"code cell {i} saved an error output")
    hp = R / "csv" / "gradcam_heat_metrics.csv"
    if hp.exists():
        import pandas as pd
        groups = set(pd.read_csv(hp)["group"])
        want = {"true positives", "false negatives (random sample)", "random true negatives", "top false positives"}
        if groups != want: problems.append(f"gradcam_heat_metrics.csv has old/unknown groups {sorted(groups)}: re-run the Grad-CAM cell")

if problems:
    print("PROBLEMS:"); [print("  -", p) for p in problems]; sys.exit(1)
print("All checks passed.")
