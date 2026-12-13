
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

folder = ROOT / "Train" / "Surface_Obstruction"

images = [
    p for p in folder.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
]

print("Total images:", len(images))

selected = random.sample(images, min(12, len(images)))

tiles = []

for path in selected:
    image = cv2.imread(str(path))

    if image is None:
        continue

    image = cv2.resize(image, (320, 240))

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

    destination = OUTPUT / "Surface_Obstruction_contact_sheet.jpg"

    cv2.imwrite(str(destination), sheet)

    print("Created:", destination)
