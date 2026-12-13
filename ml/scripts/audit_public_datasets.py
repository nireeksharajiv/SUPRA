
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import cv2


# --------------------------------------------------
# 1. DATASET PATHS
# --------------------------------------------------

SOLNET_ROOT = Path(
    r"D:\SUPRA_DATASET\public\solnet\extracted"
)

SOLARFCD_ROOT = Path(
    r"D:\SUPRA_DATASET\public\solarfcd\extracted"
    r"\SolarFCD-Final"
)

OUTPUT_DIR = Path(
    r"D:\SUPRA_DATASET\audit_reports"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. AUDIT CONFIGURATION
# --------------------------------------------------

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png"
}

MIN_WIDTH = 224
MIN_HEIGHT = 224

# This is only a review threshold, not a rejection rule.
BLUR_REVIEW_THRESHOLD = 50.0


# --------------------------------------------------
# 3. DATASET SOURCE DEFINITIONS
# --------------------------------------------------

DATASET_FOLDERS = {
    "SolNET": {
        "clean": SOLNET_ROOT / "clean" / "clean",
        "dirty": SOLNET_ROOT / "dirty" / "dirty",
    },

    "SolarFCD": {
        "Train/Healthy":
            SOLARFCD_ROOT / "Train" / "Healthy",

        "Train/Surface_Obstruction":
            SOLARFCD_ROOT / "Train" / "Surface_Obstruction",

        "Train/Structural_Fault":
            SOLARFCD_ROOT / "Train" / "Structural_Fault",

        "Train/Electrical_Fault":
            SOLARFCD_ROOT / "Train" / "Electrical_Fault",

        "Valid/Healthy":
            SOLARFCD_ROOT / "Valid" / "Healthy",

        "Valid/Surface_Obstruction":
            SOLARFCD_ROOT / "Valid" / "Surface_Obstruction",

        "Valid/Structural_Fault":
            SOLARFCD_ROOT / "Valid" / "Structural_Fault",

        "Valid/Electrical_Fault":
            SOLARFCD_ROOT / "Valid" / "Electrical_Fault",

        "Test/Healthy":
            SOLARFCD_ROOT / "Test" / "Healthy",

        "Test/Surface_Obstruction":
            SOLARFCD_ROOT / "Test" / "Surface_Obstruction",

        "Test/Structural_Fault":
            SOLARFCD_ROOT / "Test" / "Structural_Fault",

        "Test/Electrical_Fault":
            SOLARFCD_ROOT / "Test" / "Electrical_Fault",
    }
}


# --------------------------------------------------
# 4. HELPER FUNCTIONS
# --------------------------------------------------

def calculate_sha256(file_path):
    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def inspect_image(file_path):

    result = {
        "width": "",
        "height": "",
        "aspect_ratio": "",
        "blur_score": "",
        "sha256": "",
        "status": "OK",
        "review_flags": []
    }

    try:
        image = cv2.imread(str(file_path))

        if image is None:
            result["status"] = "CORRUPTED"
            return result

        height, width = image.shape[:2]

        result["width"] = width
        result["height"] = height
        result["aspect_ratio"] = round(width / height, 3)

        if width < MIN_WIDTH or height < MIN_HEIGHT:
            result["review_flags"].append("LOW_RESOLUTION")

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        blur_score = cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()

        result["blur_score"] = round(
            float(blur_score), 2
        )

        if blur_score < BLUR_REVIEW_THRESHOLD:
            result["review_flags"].append("POSSIBLE_BLUR")

        result["sha256"] = calculate_sha256(file_path)

    except Exception as error:
        result["status"] = "ERROR"
        result["review_flags"].append(str(error))

    return result


# --------------------------------------------------
# 5. RUN AUDIT
# --------------------------------------------------

records = []

summary = defaultdict(Counter)
hash_locations = defaultdict(list)

print("\n========== SUPRA DATASET AUDIT ==========\n")

for dataset_name, classes in DATASET_FOLDERS.items():

    print(f"\nScanning dataset: {dataset_name}")

    for class_name, folder in classes.items():

        if not folder.exists():
            print(f"WARNING: Missing folder: {folder}")
            continue

        image_files = sorted(
            file for file in folder.rglob("*")
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        )

        print(f"  {class_name}: {len(image_files)} images")

        for file_path in image_files:

            image_info = inspect_image(file_path)

            flags = image_info["review_flags"]

            record = {
                "dataset": dataset_name,
                "original_class": class_name,
                "filename": file_path.name,
                "path": str(file_path),
                "extension": file_path.suffix.lower(),
                "file_size_MB": round(
                    file_path.stat().st_size / (1024 * 1024), 3
                ),
                "width": image_info["width"],
                "height": image_info["height"],
                "aspect_ratio": image_info["aspect_ratio"],
                "blur_score": image_info["blur_score"],
                "sha256": image_info["sha256"],
                "status": image_info["status"],
                "review_flags": ";".join(flags)
            }

            records.append(record)

            summary[dataset_name]["total"] += 1
            summary[dataset_name][
                file_path.suffix.lower()
            ] += 1

            summary[dataset_name][
                image_info["status"]
            ] += 1

            if "LOW_RESOLUTION" in flags:
                summary[dataset_name]["low_resolution"] += 1

            if "POSSIBLE_BLUR" in flags:
                summary[dataset_name]["possible_blur"] += 1

            if image_info["sha256"]:
                hash_locations[
                    image_info["sha256"]
                ].append(str(file_path))


# --------------------------------------------------
# 6. IDENTIFY EXACT DUPLICATES
# --------------------------------------------------

duplicate_hashes = {
    image_hash: paths
    for image_hash, paths in hash_locations.items()
    if len(paths) > 1
}

duplicate_paths = {
    path
    for paths in duplicate_hashes.values()
    for path in paths
}

for record in records:
    if record["path"] in duplicate_paths:
        record["review_flags"] += (
            ";EXACT_DUPLICATE"
            if record["review_flags"]
            else "EXACT_DUPLICATE"
        )


# --------------------------------------------------
# 7. WRITE IMAGE-LEVEL CSV REPORT
# --------------------------------------------------

image_report = OUTPUT_DIR / "image_audit_report.csv"

fieldnames = list(records[0].keys()) if records else []

with image_report.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    if fieldnames:
        writer.writeheader()
        writer.writerows(records)


# --------------------------------------------------
# 8. WRITE SUMMARY REPORT
# --------------------------------------------------

summary_report = OUTPUT_DIR / "dataset_summary.csv"

with summary_report.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Dataset",
        "Total",
        "Valid",
        "Corrupted",
        "Low_Resolution",
        "Possible_Blur",
        "Exact_Duplicate_Groups"
    ])

    for dataset_name, counts in summary.items():

        dataset_duplicate_groups = sum(
            1
            for paths in duplicate_hashes.values()
            if any(
                str(SOLNET_ROOT) in path
                if dataset_name == "SolNET"
                else str(SOLARFCD_ROOT) in path
                for path in paths
            )
        )

        writer.writerow([
            dataset_name,
            counts["total"],
            counts["OK"],
            counts["CORRUPTED"],
            counts["low_resolution"],
            counts["possible_blur"],
            dataset_duplicate_groups
        ])


# --------------------------------------------------
# 9. PRINT RESULTS
# --------------------------------------------------

print("\n========== AUDIT RESULTS ==========\n")

for dataset_name, counts in summary.items():

    print(f"Dataset: {dataset_name}")
    print(f"Total images: {counts['total']}")
    print(f"Readable images: {counts['OK']}")
    print(f"Corrupted images: {counts['CORRUPTED']}")
    print(f"Low resolution: {counts['low_resolution']}")
    print(f"Possible blur: {counts['possible_blur']}")
    print()

print(f"Exact duplicate groups: {len(duplicate_hashes)}")

print("\nReports saved:")
print(image_report)
print(summary_report)

print("\n========== AUDIT COMPLETE ==========")
