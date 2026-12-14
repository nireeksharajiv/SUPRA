
import random
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2

from ml.config import get_paths

_INITIAL_PATHS = get_paths()
ROOT = _INITIAL_PATHS.solnet_root

CLASSES = {
    "clean": ROOT / "clean" / "clean",
    "dirty": ROOT / "dirty" / "dirty",
}

OUTPUT = _INITIAL_PATHS.solnet_inspection_dir

SAMPLES_PER_CLASS = 12
THUMBNAIL_SIZE = (320, 240)


def create_contact_sheet(class_name, folder, output_dir=OUTPUT):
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

        output_file = Path(output_dir) / f"{class_name}_contact_sheet.jpg"

        cv2.imwrite(str(output_file), sheet)

        print(f"Created: {output_file}")


def main():
    paths = get_paths()
    root = (
        Path(ROOT)
        if Path(ROOT) != _INITIAL_PATHS.solnet_root
        else paths.solnet_root
    )
    output_dir = (
        Path(OUTPUT)
        if Path(OUTPUT) != _INITIAL_PATHS.solnet_inspection_dir
        else paths.solnet_inspection_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    classes = {
        "clean": root / "clean" / "clean",
        "dirty": root / "dirty" / "dirty",
    }
    for class_name, folder in classes.items():
        create_contact_sheet(class_name, folder, output_dir=output_dir)


if __name__ == "__main__":
    main()
