
import cv2
import numpy as np

# Use the same dictionary as SUPRA's detector
dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

# Generate marker ID 0
marker = cv2.aruco.generateImageMarker(
    dictionary,
    0,
    800,
    borderBits=1
)

# Add a white margin around the marker
canvas = np.full((1000, 1000), 255, dtype=np.uint8)
canvas[100:900, 100:900] = marker

# Save the image
cv2.imwrite("data/aruco_test_marker_0.png", canvas)

# Display the marker
cv2.imshow("SUPRA - ArUco Test Marker ID 0", canvas)
print("Displaying marker ID 0. Press Q or ESC to quit.")

while True:
    key = cv2.waitKey(100) & 0xFF
    if key == ord("q") or key == 27:
        break

cv2.destroyAllWindows()
