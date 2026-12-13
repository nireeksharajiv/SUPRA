
import random
from pathlib import Path
import cv2

ROOT = Path(
    r"D:\SUPRA_DATASET\public\solarfcd\extracted"
    r"\SolarFCD-Final"
)

OUTPUT = Path(
    r"D:\SUPRA_DATASET\public\solarfcd\inspection"
)
OUTPUT.mkdir(parents=True, exist_ok=True)

CLASSES = ["Healthy", "Structural_Fault"]
SAMPLE_COUNT = 12
THUMB_SIZE = (320, 240)

for class_name in CLASSES:
    folder = ROOT / "Train" / class_name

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
        destination = OUTPUT / f"{class_name}_contact_sheet.jpg"
        cv2.imwrite(str(destination), sheet)
        print("Created:", destination)
