
import random
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2

from ml.config import get_paths

_INITIAL_PATHS = get_paths()
ROOT = _INITIAL_PATHS.solarfcd_root
OUTPUT = _INITIAL_PATHS.solarfcd_inspection_dir

CLASSES = ["Healthy", "Structural_Fault"]
SAMPLE_COUNT = 12
THUMB_SIZE = (320, 240)


def main():
    paths = get_paths()
    root = (
        Path(ROOT)
        if Path(ROOT) != _INITIAL_PATHS.solarfcd_root
        else paths.solarfcd_root
    )
    output_dir = (
        Path(OUTPUT)
        if Path(OUTPUT) != _INITIAL_PATHS.solarfcd_inspection_dir
        else paths.solarfcd_inspection_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    for class_name in CLASSES:
        folder = root / "Train" / class_name

        images = [
            p for p in folder.iterdir()
            if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ]

        selected = random.sample(
            images, min(SAMPLE_COUNT, len(images))
        )

        tiles = []

        for path in selected:
            image = cv2.imread(str(path))

            if image is None:
                continue

            image = cv2.resize(image, THUMB_SIZE)

            cv2.putText(
                image,
                path.name[:35],
                (5, 230),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 0),
                1
            )

            tiles.append(image)

        rows = [
            cv2.hconcat(tiles[i:i + 3])
            for i in range(0, len(tiles), 3)
        ]

        if rows:
            sheet = cv2.vconcat(rows)
            destination = output_dir / f"{class_name}_contact_sheet.jpg"
            cv2.imwrite(str(destination), sheet)
            print("Created:", destination)


if __name__ == "__main__":
    main()
