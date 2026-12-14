
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2

from ml.config import get_paths

_SAMPLE_REL_PATHS = {
    "CLEAN": [
        Path("clean") / "clean" / "20210922_094816.jpg",
        Path("clean") / "clean" / "20210919_151332_6_11zon_18_11zon.jpg",
        Path("clean") / "clean" / "20210922_094744.jpg",
        Path("clean") / "clean" / "20210922_095215_2_11zon_4_11zon_7_11zon_32_11zon.jpg",
        Path("clean") / "clean" / "20210922_095032.jpg",
    ],
    "DIRTY": [
        Path("dirty") / "dirty" / "20210916_181313(1).jpg",
        Path("dirty") / "dirty" / "20210916_131035.jpg",
        Path("dirty") / "dirty" / "20210917_105929_71_11zon.jpg",
        Path("dirty") / "dirty" / "20210917_105534.jpg",
        Path("dirty") / "dirty" / "20210916_181118.jpg",
    ],
}


def build_samples(solnet_root):
    return {
        class_name: [str(solnet_root / rel) for rel in rel_paths]
        for class_name, rel_paths in _SAMPLE_REL_PATHS.items()
    }


_INITIAL_PATHS = get_paths()
samples = build_samples(_INITIAL_PATHS.solnet_root)
output = _INITIAL_PATHS.solnet_inspection_dir


def main():
    paths = get_paths()
    solnet_root = paths.solnet_root
    output_dir = (
        Path(output)
        if Path(output) != _INITIAL_PATHS.solnet_inspection_dir
        else paths.solnet_inspection_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_samples = build_samples(solnet_root)

    for class_name, paths_list in resolved_samples.items():
        tiles = []

        for path in paths_list:
            image = cv2.imread(path)

            if image is None:
                print("Could not read:", path)
                continue

            image = cv2.resize(image, (480, 320))

            filename = Path(path).name

            cv2.putText(
                image,
                filename[:55],
                (8, 305),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1
            )

            tiles.append(image)

        if tiles:
            sheet = cv2.vconcat(tiles)

            destination = output_dir / f"selected_{class_name.lower()}.jpg"
            cv2.imwrite(str(destination), sheet)

            print("Created:", destination)


if __name__ == "__main__":
    main()
