
import cv2
from pathlib import Path

samples = {
    "CLEAN": [
        r"D:\SUPRA_DATASET\public\solnet\extracted\clean\clean\20210922_094816.jpg",
        r"D:\SUPRA_DATASET\public\solnet\extracted\clean\clean\20210919_151332_6_11zon_18_11zon.jpg",
        r"D:\SUPRA_DATASET\public\solnet\extracted\clean\clean\20210922_094744.jpg",
        r"D:\SUPRA_DATASET\public\solnet\extracted\clean\clean\20210922_095215_2_11zon_4_11zon_7_11zon_32_11zon.jpg",
        r"D:\SUPRA_DATASET\public\solnet\extracted\clean\clean\20210922_095032.jpg",
    ],
    "DIRTY": [
        r"D:\SUPRA_DATASET\public\solnet\extracted\dirty\dirty\20210916_181313(1).jpg",
        r"D:\SUPRA_DATASET\public\solnet\extracted\dirty\dirty\20210916_131035.jpg",
        r"D:\SUPRA_DATASET\public\solnet\extracted\dirty\dirty\20210917_105929_71_11zon.jpg",
        r"D:\SUPRA_DATASET\public\solnet\extracted\dirty\dirty\20210917_105534.jpg",
        r"D:\SUPRA_DATASET\public\solnet\extracted\dirty\dirty\20210916_181118.jpg",
    ],
}

output = Path(r"D:\SUPRA_DATASET\public\solnet\inspection")
output.mkdir(parents=True, exist_ok=True)

for class_name, paths in samples.items():
    tiles = []

    for path in paths:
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

        destination = output / f"selected_{class_name.lower()}.jpg"
        cv2.imwrite(str(destination), sheet)

        print("Created:", destination)
