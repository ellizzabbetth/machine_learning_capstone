"""
preprocess.py - SageMaker Processing script for NIH ChestX-ray14.

Features:
- Resumes processing by validating existing output images.
- Reprocesses missing, corrupt, or incorrectly sized images.
- Uses atomic writes to avoid incomplete output files.
- Reports processed, skipped, and failed images separately.
- Retains archives when image processing fails.
- Generates manifests using only validated images.
- Opens each source zip once per worker (not once per image).
- Trusts worker validation results instead of re-opening every output image
  (use --full-validate to force a final on-disk re-check).
"""

import argparse
import io
import json
import os
import subprocess
import sys
import tarfile
import zipfile

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from PIL import Image
except ImportError:
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "--quiet", "Pillow"
    ])
    from PIL import Image

from sklearn.model_selection import StratifiedGroupKFold


RESAMPLE = getattr(
    getattr(Image, "Resampling", Image),
    "BILINEAR"
)

META_NAMES = ("Data_Entry_2017.csv", "sample_labels.csv")

MANIFEST_COLS = [
    "Image Index",
    "label",
    "Patient ID",
    "Patient Age",
    "Patient Gender",
    "View Position",
]

KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/{slug}"


# ---------------------------------------------------------------------
# Archive and download utilities
# ---------------------------------------------------------------------

def is_archive(path: Path) -> bool:
    name = path.name.lower()
    return (
        name.endswith(".zip")
        or name.endswith(".tar.gz")
        or name.endswith(".tgz")
    )


def download_kaggle(slug: str, dest: Path):
    user = os.environ.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY")

    if not user or not key:
        sys.exit(
            "KAGGLE_USERNAME and KAGGLE_KEY must be set "
            "for --source kaggle"
        )

    dest.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "curl",
        "-sS",
        "-L",
        "--fail",
        "-C",
        "-",
        "--retry",
        "5",
        "--retry-delay",
        "10",
        "--retry-connrefused",
        "-u",
        f"{user}:{key}",
        "-o",
        str(dest),
        KAGGLE_URL.format(slug=slug),
    ]

    print(f"Downloading {slug} -> {dest}", flush=True)

    subprocess.check_call(cmd)

    print(
        f"Download finished: {dest.stat().st_size / 1e9:.2f} GB",
        flush=True
    )


# ---------------------------------------------------------------------
# Image validation
# ---------------------------------------------------------------------

def image_is_complete(path: Path, size: int) -> bool:
    """
    Return True only when an output image is a valid PNG,
    grayscale, and exactly size x size pixels.
    """

    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False

        # Verify file integrity.
        with Image.open(path) as img:
            img.verify()

        # Reopen after verify() and inspect image properties.
        with Image.open(path) as img:
            return (
                img.format == "PNG"
                and img.mode == "L"
                and img.size == (size, size)
            )

    except Exception:
        return False


# ---------------------------------------------------------------------
# Metadata preparation
# ---------------------------------------------------------------------

def prepare_metadata(meta_frames, image_names: set):

    if not meta_frames:
        sys.exit(
            "No Data_Entry_2017.csv / sample_labels.csv "
            "found in the input"
        )

    df = (
        pd.concat(meta_frames, ignore_index=True)
        .drop_duplicates("Image Index")
        .reset_index(drop=True)
    )

    df["label"] = (
        df["Finding Labels"]
        .astype(str)
        .str.contains("Pneumonia")
        .astype(int)
    )

    df["Patient Age"] = (
        df["Patient Age"]
        .astype(str)
        .str.extract(r"(\d+)")[0]
        .astype(float)
    )

    n0 = len(df)

    df = df[df["Image Index"].isin(image_names)]

    print(
        f"{len(df)} of {n0} metadata rows match available images",
        flush=True
    )

    bad_age = ~(df["Patient Age"] < 100)

    print(
        f"Dropping {int(bad_age.sum())} rows "
        "with missing/implausible age",
        flush=True
    )

    df = df[~bad_age].copy()
    df["Patient Age"] = df["Patient Age"].astype(int)

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------
# Patient-level train / validation / test split
# ---------------------------------------------------------------------

def patient_split(df: pd.DataFrame, seed: int):
    """
    Patient-level, label-stratified split:
    approximately 71% train, 14% validation, 14% test.
    """

    y = df["label"].values
    g = df["Patient ID"].values

    outer = StratifiedGroupKFold(
        n_splits=7,
        shuffle=True,
        random_state=seed
    )

    rest_idx, test_idx = next(outer.split(df, y, g))

    rest = df.iloc[rest_idx]

    inner = StratifiedGroupKFold(
        n_splits=6,
        shuffle=True,
        random_state=seed
    )

    tr_idx, va_idx = next(
        inner.split(
            rest,
            rest["label"].values,
            rest["Patient ID"].values
        )
    )

    train = rest.iloc[tr_idx]
    val = rest.iloc[va_idx]
    test = df.iloc[test_idx]

    pt = set(train["Patient ID"])
    pv = set(val["Patient ID"])
    ps = set(test["Patient ID"])

    assert not (pt & pv), "Patient leakage between train and validation"
    assert not (pt & ps), "Patient leakage between train and test"
    assert not (pv & ps), "Patient leakage between validation and test"

    return train, val, test


# ---------------------------------------------------------------------
# Training pool
# ---------------------------------------------------------------------

def build_train_pool(
    train: pd.DataFrame,
    pool_neg_ratio: float,
    seed: int
) -> pd.DataFrame:

    pos = train[train["label"] == 1]
    neg = train[train["label"] == 0]

    if pool_neg_ratio > 0:
        n_neg = min(
            len(neg),
            int(round(len(pos) * pool_neg_ratio))
        )

        neg = neg.sample(
            n=n_neg,
            random_state=seed
        )

    return (
        pd.concat([pos, neg], ignore_index=True)
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------
# Image processing worker
# ---------------------------------------------------------------------

_ZIP_CACHE = {}


def _open_zip(path: str) -> zipfile.ZipFile:
    """One ZipFile handle per worker process and archive (re-parsing the central
    directory for every image is wasted work)."""
    zf = _ZIP_CACHE.get(path)
    if zf is None:
        for old in _ZIP_CACHE.values():
            old.close()
        _ZIP_CACHE.clear()
        zf = _ZIP_CACHE[path] = zipfile.ZipFile(path)
    return zf


def resize_one(task):
    """
    Process one image.

    Returns:
        ("processed", None)
        ("skipped", None)
        ("failed", (filename, error))
    """

    src_kind, src_path, member, dest_str, size = task

    dest = Path(dest_str)

    # Resume behavior: skip only validated images.
    if image_is_complete(dest, size):
        return "skipped", None

    temp = dest.with_name(
        f".{dest.name}.{os.getpid()}.tmp"
    )

    try:
        dest.parent.mkdir(parents=True, exist_ok=True)

        # Read source image.
        if src_kind == "file":

            with Image.open(src_path) as source:
                source.load()
                img = source.copy()

        elif src_kind == "zip":

            zf = _open_zip(src_path)
            with zf.open(member) as fh:
                with Image.open(io.BytesIO(fh.read())) as source:
                    source.load()
                    img = source.copy()

        elif src_kind == "tar":

            with tarfile.open(src_path, "r:gz") as tf:

                member_obj = tf.getmember(member)
                fh = tf.extractfile(member_obj)

                if fh is None:
                    raise RuntimeError(
                        f"Could not extract {member}"
                    )

                with fh:
                    with Image.open(io.BytesIO(fh.read())) as source:
                        source.load()
                        img = source.copy()

        else:
            raise ValueError(
                f"Unknown source kind: {src_kind}"
            )

        # Convert to grayscale and resize.
        processed = (
            img.convert("L")
            .resize((size, size), RESAMPLE)
        )

        # Write to temporary file first.
        processed.save(temp, format="PNG")

        # Validate temporary output before replacing destination.
        if not image_is_complete(temp, size):
            raise RuntimeError(
                "Temporary output failed image validation"
            )

        # Atomic replacement prevents partial output files.
        os.replace(temp, dest)

        return "processed", None

    except Exception as exc:

        try:
            temp.unlink(missing_ok=True)
        except Exception:
            pass

        return "failed", (dest_str, repr(exc))


# ---------------------------------------------------------------------
# Parallel processing
# ---------------------------------------------------------------------

def run_tasks(tasks, workers: int, label: str):
    """
    Process tasks and separately count:
    - newly processed images
    - validated images skipped
    - failed images
    Also returns the set of destination paths validated along the way.
    """

    if not tasks:
        print(f"  [{label}] No images to process.", flush=True)
        return 0, 0, [], set()

    processed = 0
    skipped = 0
    failures = []
    good = set()      # destinations validated by the worker (processed or skipped)

    workers = max(1, workers)

    with ProcessPoolExecutor(max_workers=workers) as executor:

        results = executor.map(
            resize_one,
            tasks,
            chunksize=64
        )

        for i, (task, (status, err)) in enumerate(zip(tasks, results), 1):

            if status == "processed":
                processed += 1
                good.add(task[3])

            elif status == "skipped":
                skipped += 1
                good.add(task[3])

            else:
                failures.append(err)

            if i % 2000 == 0 or i == len(tasks):

                print(
                    f"  [{label}] "
                    f"{i}/{len(tasks)} checked | "
                    f"processed={processed} | "
                    f"skipped={skipped} | "
                    f"failed={len(failures)}",
                    flush=True
                )

    return processed, skipped, failures, good


# ---------------------------------------------------------------------
# Input discovery
# ---------------------------------------------------------------------

def discover_inputs(roots):

    meta_frames = []
    archives = {}
    loose_pngs = {}

    for root in roots:

        p = Path(root)

        if not p.exists():
            continue

        files = [p] if p.is_file() else sorted(p.rglob("*"))

        for f in files:

            if not f.is_file() or "__MACOSX" in str(f):
                continue

            if is_archive(f):
                archives[f.name] = f

            elif f.name.lower().endswith(".png"):
                loose_pngs[f.name] = f

            elif f.name in META_NAMES:
                meta_frames.append(pd.read_csv(f))

    return (
        meta_frames,
        dict(sorted(archives.items())),
        loose_pngs
    )


# ---------------------------------------------------------------------
# Archive indexing
# ---------------------------------------------------------------------

def index_archives_for_metadata(
    archives,
    loose_pngs,
    meta_frames
):

    available_names = set(loose_pngs.keys())

    for arch_name, arch_path in archives.items():

        lower = arch_path.name.lower()

        if lower.endswith(".zip"):

            with zipfile.ZipFile(arch_path) as zf:

                for member in zf.namelist():

                    if "__MACOSX" in member or member.endswith("/"):
                        continue

                    base = os.path.basename(member)

                    if member.lower().endswith(".png"):
                        available_names.add(base)

                    elif base in META_NAMES:

                        with zf.open(member) as fh:
                            meta_frames.append(pd.read_csv(fh))

        elif lower.endswith(".tar.gz") or lower.endswith(".tgz"):

            with tarfile.open(arch_path, "r:gz") as tf:

                for info in tf.getmembers():

                    if (
                        not info.isfile()
                        or "__MACOSX" in info.name
                    ):
                        continue

                    base = os.path.basename(info.name)

                    if info.name.lower().endswith(".png"):
                        available_names.add(base)

                    elif base in META_NAMES:

                        fh = tf.extractfile(info)

                        if fh is not None:
                            meta_frames.append(pd.read_csv(fh))

    return available_names


# ---------------------------------------------------------------------
# Output target mapping
# ---------------------------------------------------------------------

def build_target_map(splits_dict, out_dir: Path):

    target_map = {}

    for split_name, frame in splits_dict.items():

        for fname in frame["Image Index"]:

            target_map.setdefault(fname, []).append(
                str(
                    out_dir
                    / split_name
                    / "images"
                    / fname
                )
            )

    return target_map


# ---------------------------------------------------------------------
# Command-line arguments
# ---------------------------------------------------------------------

def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--source",
        choices=["kaggle", "local"],
        default="local"
    )

    p.add_argument(
        "--kaggle-dataset",
        default="nih-chest-xrays/data"
    )

    p.add_argument(
        "--input-dir",
        default="/opt/ml/processing/input"
    )

    p.add_argument(
        "--work-dir",
        default="/opt/ml/processing/work"
    )

    p.add_argument(
        "--output-dir",
        default="/opt/ml/processing/output"
    )

    p.add_argument(
        "--img-size",
        type=int,
        default=224
    )

    p.add_argument(
        "--train-neg-ratio",
        type=float,
        default=10.0
    )

    p.add_argument(
        "--train-pool-neg-ratio",
        type=float,
        default=0.0
    )

    p.add_argument(
        "--keep-archives",
        action="store_true"
    )

    p.add_argument(
        "--seed",
        type=int,
        default=42
    )

    p.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 2
    )

    p.add_argument(
        "--limit",
        type=int,
        default=0
    )

    p.add_argument(
        "--full-validate",
        action="store_true",
        help="re-open every output image at the end instead of trusting worker results"
    )

    return p.parse_args()


# ---------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------

def main():

    a = parse_args()

    if a.img_size <= 0:
        sys.exit("--img-size must be greater than zero")

    if a.workers <= 0:
        sys.exit("--workers must be greater than zero")

    out = Path(a.output_dir)
    work = Path(a.work_dir)

    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    roots = [Path(a.input_dir)]

    if a.source == "kaggle":

        zip_path = work / "nih-chest-xrays-data.zip"

        download_kaggle(
            a.kaggle_dataset,
            zip_path
        )

        roots.append(zip_path)

    # Discover input files.
    meta_frames, archives, loose_pngs = discover_inputs(roots)

    print(
        f"Found {len(archives)} archives and "
        f"{len(loose_pngs)} loose PNG files.",
        flush=True
    )

    # Index all available image names and metadata.
    available_names = index_archives_for_metadata(
        archives,
        loose_pngs,
        meta_frames
    )

    # Prepare metadata.
    df = prepare_metadata(
        meta_frames,
        available_names
    )

    if a.limit:
        df = (
            df.sample(
                n=min(a.limit, len(df)),
                random_state=a.seed
            )
            .reset_index(drop=True)
        )

    # Split by patient.
    train, val, test = patient_split(
        df,
        a.seed
    )

    # Build training pool.
    pool = build_train_pool(
        train,
        a.train_pool_neg_ratio,
        a.seed
    )

    splits = {
        "train": pool,
        "val": val,
        "test": test
    }

    target_map = build_target_map(
        splits,
        out
    )

    print(
        f"Images required by output splits: "
        f"{len(target_map)}",
        flush=True
    )

    total_processed = 0
    total_skipped = 0
    failures = []
    good_dests = set()

    # -------------------------------------------------------------
    # Process loose PNG files.
    # -------------------------------------------------------------

    loose_tasks = []

    for fname, fpath in loose_pngs.items():

        if fname in target_map:

            for dest in target_map[fname]:

                loose_tasks.append(
                    (
                        "file",
                        str(fpath),
                        "",
                        dest,
                        a.img_size
                    )
                )

    p, s, f_loose, g_loose = run_tasks(
        loose_tasks,
        a.workers,
        "loose"
    )

    good_dests |= g_loose
    total_processed += p
    total_skipped += s
    failures.extend(f_loose)

    # -------------------------------------------------------------
    # Process archives.
    # -------------------------------------------------------------

    for arch_name, arch_path in archives.items():

        if not arch_path.exists():
            continue

        arch_tasks = []

        lower = arch_path.name.lower()

        if lower.endswith(".zip"):

            with zipfile.ZipFile(arch_path) as zf:

                for member in zf.namelist():

                    base = os.path.basename(member)

                    if (
                        base in target_map
                        and member.lower().endswith(".png")
                        and not member.endswith("/")
                    ):

                        for dest in target_map[base]:

                            arch_tasks.append(
                                (
                                    "zip",
                                    str(arch_path),
                                    member,
                                    dest,
                                    a.img_size
                                )
                            )

        elif lower.endswith(".tar.gz") or lower.endswith(".tgz"):

            with tarfile.open(arch_path, "r:gz") as tf:

                for info in tf.getmembers():

                    if not info.isfile():
                        continue

                    base = os.path.basename(info.name)

                    if (
                        base in target_map
                        and info.name.lower().endswith(".png")
                    ):

                        for dest in target_map[base]:

                            arch_tasks.append(
                                (
                                    "tar",
                                    str(arch_path),
                                    info.name,
                                    dest,
                                    a.img_size
                                )
                            )

        print(
            f"\nProcessing archive {arch_name} "
            f"({len(arch_tasks)} needed image tasks)...",
            flush=True
        )

        p, s, f_arch, g_arch = run_tasks(
            arch_tasks,
            a.workers,
            arch_name
        )

        good_dests |= g_arch
        total_processed += p
        total_skipped += s
        failures.extend(f_arch)

        # Delete only when this archive's tasks all succeeded.
        # If any image failed, retain the archive for recovery.
        if not a.keep_archives and arch_path.exists():

            if not f_arch:

                arch_path.unlink()

                print(
                    f"Removed temporary archive {arch_name} "
                    "to free disk.",
                    flush=True
                )

            else:

                print(
                    f"Retaining archive {arch_name}: "
                    f"{len(f_arch)} image tasks failed.",
                    flush=True
                )

    # -------------------------------------------------------------
    # Final output validation.
    # -------------------------------------------------------------

    # Every output was validated by a worker (processed: temp file checked before
    # the atomic replace; skipped: existing file checked). Re-opening ~100k files
    # serially in the main process is redundant, so by default a target is valid
    # iff a worker reported it good. --full-validate re-checks the files on disk.
    print("\nValidating output images...", flush=True)

    def output_ok(split_name, fname) -> bool:
        image_path = out / split_name / "images" / fname
        if a.full_validate:
            return image_is_complete(image_path, a.img_size)
        return str(image_path) in good_dests

    missing_targets = []
    valid_by_split = {}

    for split_name, frame in splits.items():

        mask = frame["Image Index"].map(
            lambda fname, s=split_name: output_ok(s, fname)
        )
        valid_by_split[split_name] = mask

        missing_targets.extend(
            f"{split_name}/{fname}"
            for fname in frame.loc[~mask, "Image Index"]
        )

    # -------------------------------------------------------------
    # Create manifests using only valid images.
    # -------------------------------------------------------------

    summary = {
        "args": vars(a),
        "processed_images": total_processed,
        "skipped_images": total_skipped,
        "failed_images": len(missing_targets),
        "failure_details": failures[:100],
        "missing_images": missing_targets[:100],
        "splits": {}
    }

    for name, frame in splits.items():

        ok = frame.loc[valid_by_split[name]].copy()

        manifest_dir = out / name
        manifest_dir.mkdir(parents=True, exist_ok=True)

        ok[MANIFEST_COLS].to_csv(
            manifest_dir / "manifest.csv",
            index=False
        )

        summary["splits"][name] = {
            "images": int(len(ok)),
            "patients": int(ok["Patient ID"].nunique()),
            "positives": int(ok["label"].sum()),
            "prevalence": (
                float(ok["label"].mean())
                if len(ok)
                else None
            )
        }

    # -------------------------------------------------------------
    # Save split assignments.
    # -------------------------------------------------------------

    meta_dir = out / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    assign = df.copy()

    assign["split"] = "train_unused"

    assign.loc[
        assign["Image Index"].isin(
            set(pool["Image Index"])
        ),
        "split"
    ] = "train"

    assign.loc[
        assign["Image Index"].isin(
            set(val["Image Index"])
        ),
        "split"
    ] = "val"

    assign.loc[
        assign["Image Index"].isin(
            set(test["Image Index"])
        ),
        "split"
    ] = "test"

    assign.to_csv(
        meta_dir / "split_assignments.csv",
        index=False
    )

    # -------------------------------------------------------------
    # Save summary.
    # -------------------------------------------------------------

    with open(meta_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nProcessing summary:", flush=True)

    print(
        json.dumps(
            {
                "processed": total_processed,
                "skipped": total_skipped,
                "missing_or_invalid": len(missing_targets),
                "task_failures": len(failures),
                "splits": summary["splits"]
            },
            indent=2
        ),
        flush=True
    )

    if failures:
        print(
            f"\nProcessing failures (first 10): "
            f"{failures[:10]}",
            flush=True
        )

    if missing_targets:
        print(
            f"\nMissing or invalid images (first 20): "
            f"{missing_targets[:20]}",
            flush=True
        )

    # Preserve the original 1% failure threshold,
    # but use the final validated output count.
    if (
        len(missing_targets)
        > 0.01 * max(1, len(target_map))
    ):
        sys.exit(
            "More than 1% of required output images "
            "are missing or invalid."
        )


if __name__ == "__main__":
    main()