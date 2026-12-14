
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from ml.config import get_paths
from ml.inference import CLASS_NAMES as CLASSES


# Configuration
IMAGE_DIR = get_paths().demo_samples_dir
IMAGE_SIZE = 224

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Preprocessing
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Create an untrained MobileNetV3
model = models.mobilenet_v3_small(weights=None)

model.classifier[-1] = nn.Linear(
    model.classifier[-1].in_features,
    len(CLASSES)
)

model = model.to(DEVICE)
model.eval()


print("=" * 50)
print("SUPRA DEMO IMAGE INFERENCE TEST")
print("=" * 50)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# Test images
for class_name in CLASSES:

    image_path = IMAGE_DIR / f"{class_name}.jpg"

    if not image_path.exists():
        print(f"\nMissing image: {image_path}")
        continue

    image = Image.open(image_path).convert("RGB")

    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    # Measure inference time
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    elapsed = (time.perf_counter() - start) * 1000

    scores = probabilities[0].cpu().tolist()

    print(f"\nImage: {class_name}.jpg")
    print("Input shape:", tuple(input_tensor.shape))
    print("Output shape:", tuple(output.shape))
    print("Class scores:")

    for name, score in zip(CLASSES, scores):
        print(f"  {name}: {score * 100:.2f}%")

    print(f"Inference time: {elapsed:.2f} ms")

print("\n" + "=" * 50)
print("DEMO INFERENCE PIPELINE TEST COMPLETED")
print("Scores are NOT valid solar-panel predictions.")
print("=" * 50)
