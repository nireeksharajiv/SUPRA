
import cv2
from pathlib import Path

from ml.inference import SUPRAClassifier


IMAGE_DIR = Path(r"D:\SUPRA_DATASET\demo_samples")

# Explicitly enable untrained demo mode
classifier = SUPRAClassifier(
    allow_untrained=True
)

print("\n===================================")
print("SUPRA FRAME INFERENCE TEST")
print("===================================")

for name in ["clean", "dusty", "damaged"]:

    image_path = IMAGE_DIR / f"{name}.jpg"

    frame = cv2.imread(str(image_path))

    if frame is None:
        print(f"Could not load: {image_path}")
        continue

    result = classifier.classify_frame(frame)

    print(f"\nImage: {name}.jpg")
    print("Input shape:", frame.shape)
    print("Predicted class:", result["predicted_class"])
    print("Raw prediction:", result["raw_prediction"])
    print("Status:", result["status"])
    print("Model trained:", result["model_trained"])
    print("Confidence:", result["confidence"], "%")
    print("Inference time:", result["inference_time_ms"], "ms")

    print("Probabilities:")

    for class_name, probability in result["probabilities"].items():
        print(f"  {class_name}: {probability}%")

print("\nFRAME INFERENCE TEST COMPLETED")
