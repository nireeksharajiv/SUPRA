
import random
from pathlib import Path

import cv2

ROOT = Path(r"D:\SUPRA_DATASET\public\solnet\extracted")

CLASSES = {
    "clean": ROOT / "clean" / "clean",
    "dirty": ROOT / "dirty" / "dirty",
}

OUTPUT = Path(r"D:\SUPRA_DATASET\public\solnet\inspection")
OUTPUT.mkdir(parents=True, exist_ok=True)

SAMPLES_PER_CLASS = 12
THUMBNAIL_SIZE = (320, 240)


def create_contact_sheet(class_name, folder):
    images = list(folder.glob("*.jpg"))

    if not images:
        print(f"No JPG images found: {folder}")
        return

    selected = random.sample(
        images,
        min(SAMPLES_PER_CLASS, len(images))
    )

    thumbnails = []

    for image_path in selected:
        image = cv2.imread(str(image_path))

        if image is None:
            continue

        image = cv2.resize(image, THUMBNAIL_SIZE)

        cv2.putText(
            image,
            image_path.name[:35],
            (5, 225),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 0),
            1
        )

        thumbnails.append(image)

    rows = []

    for i in range(0, len(thumbnails), 3):
        row = thumbnails[i:i + 3]

        while len(row) < 3:
            row.append(
                255 * (0 * row[0])
            )

        rows.append(cv2.hconcat(row))

    if rows:
        sheet = cv2.vconcat(rows)

        output_file = OUTPUT / f"{class_name}_contact_sheet.jpg"

        cv2.imwrite(str(output_file), sheet)

        print(f"Created: {output_file}")


for class_name, folder in CLASSES.items():
    create_contact_sheet(class_name, folder)
