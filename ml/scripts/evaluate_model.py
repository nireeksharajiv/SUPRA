
from pathlib import Path
import json
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

from ml.inference import CLASS_NAMES, resolve_checkpoint_classes


# ==================================================
# CONFIGURATION
# ==================================================

DATA_ROOT = Path(
    r"D:\SUPRA_DATASET\supra_camera\processed"
)

MODEL_PATH = Path(
    r"D:\SUPRA_DATASET\supra_camera\models\supra_mobilenetv3_best.pth"
)

RESULTS_DIR = Path(
    r"D:\SUPRA_DATASET\supra_camera\evaluation"
)

IMAGE_SIZE = 224
BATCH_SIZE = 16
NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==================================================
# IMAGE TRANSFORM
# ==================================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==================================================
# LOAD MODEL
# ==================================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    classes, class_to_idx = resolve_checkpoint_classes(
        checkpoint,
        expected_classes=CLASS_NAMES
    )

    model = models.mobilenet_v3_small(
        weights=None
    )

    input_features = model.classifier[-1].in_features

    model.classifier[-1] = nn.Linear(
        input_features,
        len(classes)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    return model, classes, class_to_idx


# ==================================================
# EVALUATE MODEL
# ==================================================

def evaluate(model, loader):

    actual_labels = []
    predicted_labels = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            actual_labels.extend(
                labels.numpy().tolist()
            )

            predicted_labels.extend(
                predictions.cpu().numpy().tolist()
            )

    return actual_labels, predicted_labels


# ==================================================
# MAIN
# ==================================================

def main():

    print("\n================================")
    print(" SUPRA MODEL EVALUATION")
    print("================================")

    test_dir = DATA_ROOT / "test"

    if not test_dir.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {test_dir}"
        )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model, classes, class_to_idx = load_model()

    test_data = datasets.ImageFolder(
        test_dir,
        transform=transform
    )

    if test_data.classes != classes or test_data.class_to_idx != class_to_idx:
        raise ValueError(
            "Test dataset classes do not match model classes: "
            f"test={test_data.class_to_idx}, model={class_to_idx}"
        )

    if len(test_data) == 0:
        raise ValueError("Test dataset is empty.")

    print("Device:", DEVICE)
    print("Classes:", classes)
    print("Class mapping:", class_to_idx)
    print("Test images:", len(test_data))

    test_loader = DataLoader(
        test_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    actual, predicted = evaluate(
        model,
        test_loader
    )

    accuracy = accuracy_score(
        actual,
        predicted
    )

    report = classification_report(
        actual,
        predicted,
        labels=list(range(len(classes))),
        target_names=classes,
        zero_division=0,
        output_dict=True
    )

    print("\n========== RESULTS ==========")

    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")

    print(
        classification_report(
            actual,
            predicted,
            labels=list(range(len(classes))),
            target_names=classes,
            zero_division=0
        )
    )

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=list(range(len(classes)))
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=classes
    )

    display.plot(
        cmap="Blues",
        values_format="d"
    )

    plt.title("SUPRA Solar Panel Classification")
    plt.tight_layout()

    confusion_path = (
        RESULTS_DIR / "confusion_matrix.png"
    )

    plt.savefig(
        confusion_path,
        dpi=200
    )

    plt.close()

    metrics = {
        "test_accuracy": accuracy,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "classes": classes,
        "class_to_idx": class_to_idx,
        "test_images": len(test_data)
    }

    metrics_path = (
        RESULTS_DIR / "evaluation_metrics.json"
    )

    with metrics_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    print("\nEvaluation completed.")

    print("Metrics:", metrics_path)
    print("Confusion matrix:", confusion_path)


if __name__ == "__main__":
    main()
