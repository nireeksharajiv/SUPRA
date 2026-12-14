
from pathlib import Path
import random
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PIL import Image, ImageDraw

from ml.config import get_paths

_INITIAL_PATHS = get_paths()
OUTPUT = _INITIAL_PATHS.demo_samples_dir

WIDTH, HEIGHT = 640, 480


def create_panel(condition, output_dir=OUTPUT):
    image = Image.new("RGB", (WIDTH, HEIGHT), "#d9e2e8")
    draw = ImageDraw.Draw(image)

    # Panel outer frame
    draw.rectangle(
        (70, 50, 570, 430),
        fill="#263746",
        outline="#111827",
        width=8
    )

    # Solar cells
    for row in range(4):
        for col in range(6):
            x1 = 85 + col * 80
            y1 = 65 + row * 88
            x2 = x1 + 72
            y2 = y1 + 80

            draw.rectangle(
                (x1, y1, x2, y2),
                fill="#164c75",
                outline="#9bb5c7",
                width=2
            )

    if condition == "dusty":
        random.seed(42)
        for _ in range(2500):
            x = random.randint(80, 560)
            y = random.randint(60, 420)
            shade = random.choice([
                "#a99b7d", "#c2b89e", "#d0c5a8"
            ])
            draw.point((x, y), fill=shade)

    elif condition == "damaged":
        # Artificial crack-like lines
        draw.line(
            [(250, 110), (285, 165), (270, 220),
             (330, 275), (310, 350)],
            fill="#f0d7d7",
            width=5
        )
        draw.line(
            [(285, 165), (350, 145), (390, 180)],
            fill="#f0d7d7",
            width=4
        )

    image.save(Path(output_dir) / f"{condition}.jpg", quality=95)


def main():
    output_dir = (
        Path(OUTPUT)
        if Path(OUTPUT) != _INITIAL_PATHS.demo_samples_dir
        else get_paths().demo_samples_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    for condition in ["clean", "dusty", "damaged"]:
        create_panel(condition, output_dir=output_dir)

    print("Demo images created successfully:")
    for path in output_dir.glob("*.jpg"):
        print(path)


if __name__ == "__main__":
    main()
