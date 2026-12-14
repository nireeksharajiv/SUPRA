
from pathlib import Path
from collections import defaultdict
import hashlib
import random
import shutil
import csv
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2

from ml.config import get_paths


# ==================================================
# CONFIGURATION
# ==================================================

_INITIAL_PATHS = get_paths()
RAW_ROOT = _INITIAL_PATHS.raw_camera_dir
OUTPUT_ROOT = _INITIAL_PATHS.processed_dir

# Alphabetical order matching torchvision.datasets.ImageFolder
CLASSES = ["clean", "damaged", "dusty"]

SPLITS = ["train", "validation", "test"]

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SEED = 42

MIN_IMAGE_WIDTH = 100
MIN_IMAGE_HEIGHT = 100

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ==================================================
# HASH CALCULATION
# ==================================================

def calculate_hash(image_path):
    """Calculate SHA-256 hash of an image."""

    digest = hashlib.sha256()

    with image_path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


# ==================================================
# IMAGE VALIDATION
# ==================================================

def validate_image(image_path):
    """
    Validate image readability and minimum dimensions.

    Returns:
        tuple: (is_valid, reason)
    """

    try:

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_COLOR
        )

        if image is None:
            return False, "Unreadable image"

        height, width = image.shape[:2]

        if (
            width < MIN_IMAGE_WIDTH
            or height < MIN_IMAGE_HEIGHT
        ):
            return False, "Image resolution too low"

        return True, "Valid"

    except Exception as error:

        return False, str(error)


# ==================================================
# COLLECT IMAGES
# ==================================================

def collect_images():
    """
    Collect valid images.

    Exact duplicate images are detected using SHA-256.
    Duplicate images are skipped globally across classes.
    """

    records = []

    seen_hashes = {}

    invalid_count = 0
    duplicate_count = 0

    for class_name in CLASSES:

        class_dir = RAW_ROOT / class_name

        if not class_dir.exists():

            raise FileNotFoundError(
                f"Missing class directory: {class_dir}"
            )

        print(f"\nScanning class: {class_name}")

        image_paths = sorted(
            class_dir.rglob("*")
        )

        class_count = 0

        for image_path in image_paths:

            if not image_path.is_file():
                continue

            if (
                image_path.suffix.lower()
                not in VALID_EXTENSIONS
            ):
                continue

            is_valid, reason = validate_image(
                image_path
            )

            if not is_valid:

                print(
                    f"[INVALID] {image_path.name}: {reason}"
                )

                invalid_count += 1
                continue

            image_hash = calculate_hash(
                image_path
            )

            if image_hash in seen_hashes:

                previous_class = seen_hashes[
                    image_hash
                ]

                print(
                    f"[DUPLICATE] {image_path.name} "
                    f"(previous class: {previous_class})"
                )

                duplicate_count += 1
                continue

            seen_hashes[image_hash] = class_name

            records.append({
                "path": image_path,
                "class": class_name,
                "hash": image_hash
            })

            class_count += 1

        print(
            f"Valid unique images: {class_count}"
        )

    print("\n========== COLLECTION SUMMARY ==========")

    print(f"Total unique images: {len(records)}")
    print(f"Invalid images: {invalid_count}")
    print(f"Duplicate images: {duplicate_count}")

    return records


# ==================================================
# DATASET SPLITTING
# ==================================================

def split_dataset(records):
    """
    Split images independently for each class.

    Ratios:
        Training:   70%
        Validation: 15%
        Testing:    15%
    """

    rng = random.Random(SEED)

    splits = defaultdict(list)

    for class_name in CLASSES:

        class_records = [
            record
            for record in records
            if record["class"] == class_name
        ]

        rng.shuffle(class_records)

        total = len(class_records)

        if total < 3:

            raise ValueError(
                f"Class '{class_name}' has only {total} "
                "unique images. At least 3 are required "
                "to create all three splits."
            )

        train_end = int(
            total * TRAIN_RATIO
        )

        val_end = train_end + int(
            total * VAL_RATIO
        )

        splits["train"].extend(
            class_records[:train_end]
        )

        splits["validation"].extend(
            class_records[train_end:val_end]
        )

        splits["test"].extend(
            class_records[val_end:]
        )

    return splits


# ==================================================
# OUTPUT DIRECTORY PREPARATION
# ==================================================

def prepare_output_directories():
    """
    Create clean output directories.

    Existing processed split folders are removed
    before generating a new dataset.

    Raw images are never modified.
    """

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    for split_name in SPLITS:

        split_dir = OUTPUT_ROOT / split_name

        if split_dir.exists():

            shutil.rmtree(split_dir)

        for class_name in CLASSES:

            (
                split_dir / class_name
            ).mkdir(
                parents=True,
                exist_ok=True
            )


# ==================================================
# SAVE DATASET
# ==================================================

def save_dataset(splits):
    """
    Copy images into their corresponding split folders
    and generate a CSV report.
    """

    report_path = (
        OUTPUT_ROOT / "dataset_report.csv"
    )

    with report_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "filename",
                "original_path",
                "class",
                "split",
                "sha256"
            ]
        )

        writer.writeheader()

        for split_name in SPLITS:

            records = splits[split_name]

            for index, record in enumerate(records):

                class_name = record["class"]

                destination_dir = (
                    OUTPUT_ROOT
                    / split_name
                    / class_name
                )

                filename = (
                    f"{class_name}_"
                    f"{index:05d}"
                    f"{record['path'].suffix.lower()}"
                )

                destination = (
                    destination_dir / filename
                )

                shutil.copy2(
                    record["path"],
                    destination
                )

                writer.writerow({

                    "filename": filename,

                    "original_path": str(
                        record["path"]
                    ),

                    "class": class_name,

                    "split": split_name,

                    "sha256": record["hash"]

                })


# ==================================================
# DATASET REPORT
# ==================================================

def print_dataset_summary(splits):

    print("\n========== DATASET DISTRIBUTION ==========")

    for split_name in SPLITS:

        records = splits[split_name]

        print(
            f"\n{split_name.upper()}: "
            f"{len(records)} images"
        )

        for class_name in CLASSES:

            count = sum(
                record["class"] == class_name
                for record in records
            )

            print(
                f"  {class_name}: {count}"
            )

    print("\n==========================================")


# ==================================================
# MAIN
# ==================================================

def main():

    print("\n========================================")
    print("       SUPRA DATASET PREPARATION")
    print("========================================")

    if not RAW_ROOT.exists():

        raise FileNotFoundError(
            f"Raw dataset folder not found: {RAW_ROOT}"
        )

    # Check that all three class folders exist.
    for class_name in CLASSES:

        class_dir = RAW_ROOT / class_name

        if not class_dir.exists():

            raise FileNotFoundError(
                f"Missing class folder: {class_dir}"
            )

    print("\nStep 1: Collecting and validating images")

    records = collect_images()

    if not records:

        raise RuntimeError(
            "\nNo valid images found. "
            "Collect real labelled images first."
        )

    # Ensure each class contains enough images.
    for class_name in CLASSES:

        count = sum(
            record["class"] == class_name
            for record in records
        )

        print(
            f"{class_name}: {count} images"
        )

        if count < 3:

            raise ValueError(
                f"Not enough images in class '{class_name}'. "
                "At least 3 unique images are required."
            )

    print("\nStep 2: Splitting dataset")

    splits = split_dataset(records)

    print_dataset_summary(splits)

    print("\nStep 3: Preparing output directories")

    prepare_output_directories()

    print("\nStep 4: Copying images and creating CSV report")

    save_dataset(splits)

    print("\n========== COMPLETED ==========")

    print(
        f"Processed dataset: {OUTPUT_ROOT}"
    )

    print(
        f"Dataset report: "
        f"{OUTPUT_ROOT / 'dataset_report.csv'}"
    )


if __name__ == "__main__":

    main()
