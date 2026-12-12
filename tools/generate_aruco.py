
import cv2
import os

# Output directory
OUTPUT_DIR = "data/aruco/markers"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ArUco dictionary
aruco_dict = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

# Generate marker IDs 0 to 4
for marker_id in range(5):
    marker = cv2.aruco.generateImageMarker(
        aruco_dict,
        marker_id,
        1000,
        borderBits=1
    )

    filename = os.path.join(
        OUTPUT_DIR,
        f"aruco_4x4_50_id_{marker_id}.png"
    )

    cv2.imwrite(filename, marker)
    print(f"Generated: {filename}")

print("All five ArUco markers generated.")
