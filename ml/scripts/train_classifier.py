
from pathlib import Path
import copy
import json
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import MobileNet_V3_Small_Weights

from ml.inference import CLASS_NAMES as CLASSES


# ==================================================
# CONFIGURATION
# ==================================================

DATA_ROOT = Path(
    r"D:\SUPRA_DATASET\supra_camera\processed"
)

MODEL_DIR = Path(
    r"D:\SUPRA_DATASET\supra_camera\models"
)

MODEL_PATH = MODEL_DIR / "supra_mobilenetv3_best.pth"
INFO_PATH = MODEL_DIR / "model_info.json"

IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 0.001
PATIENCE = 5

NUM_WORKERS = 0
SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==================================================
# IMAGE TRANSFORMS
# ==================================================

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(8),
    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==================================================
# LOAD DATASET
# ==================================================

def load_datasets():

    train_dir = DATA_ROOT / "train"
    val_dir = DATA_ROOT / "validation"

    if not train_dir.exists():
        raise FileNotFoundError(train_dir)

    if not val_dir.exists():
        raise FileNotFoundError(val_dir)

    train_data = datasets.ImageFolder(
        train_dir,
        transform=train_transform
    )

    val_data = datasets.ImageFolder(
        val_dir,
        transform=eval_transform
    )

    expected_class_to_idx = {name: idx for idx, name in enumerate(CLASSES)}

    if train_data.classes != CLASSES or train_data.class_to_idx != expected_class_to_idx:
        raise ValueError(
            f"Expected classes {CLASSES} ({expected_class_to_idx}), "
            f"found {train_data.classes} ({train_data.class_to_idx})"
        )

    if val_data.classes != CLASSES or val_data.class_to_idx != train_data.class_to_idx:
        raise ValueError(
            f"Validation classes do not match training: "
            f"{val_data.classes} ({val_data.class_to_idx})"
        )

    if len(train_data) == 0 or len(val_data) == 0:
        raise ValueError("Dataset is empty.")

    print("\nDataset summary")
    print("-------------------------")
    print("Classes:", train_data.classes)
    print("Class mapping:", train_data.class_to_idx)
    print("Training images:", len(train_data))
    print("Validation images:", len(val_data))

    return train_data, val_data


# ==================================================
# CREATE MOBILENETV3 MODEL
# ==================================================

def create_model():

    print("\nLoading pretrained MobileNetV3 Small...")

    weights = MobileNet_V3_Small_Weights.DEFAULT

    model = models.mobilenet_v3_small(
        weights=weights
    )

    # Freeze pretrained feature extractor.
    for parameter in model.features.parameters():
        parameter.requires_grad = False

    # Replace final classification layer.
    input_features = model.classifier[-1].in_features

    model.classifier[-1] = nn.Linear(
        input_features,
        len(CLASSES)
    )

    return model


# ==================================================
# TRAIN / VALIDATION EPOCH
# ==================================================

def run_epoch(model, loader, criterion, optimizer=None):

    training = optimizer is not None

    if training:
        model.train()

        # Keep frozen feature extractor in evaluation mode.
        model.features.eval()

    else:
        model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            outputs = model(images)

            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += (
            loss.item() * images.size(0)
        )

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


# ==================================================
# MAIN TRAINING FUNCTION
# ==================================================

def main():

    print("\n================================")
    print(" SUPRA SOLAR PANEL CLASSIFIER")
    print(" MobileNetV3 Small Training")
    print("================================")

    print("\nDevice:", DEVICE)

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    else:

        print("WARNING: CUDA unavailable. Using CPU.")

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train_data, val_data = load_datasets()

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )

    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    model = create_model().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.classifier.parameters(),
        lr=LEARNING_RATE
    )

    best_accuracy = -1.0
    best_state = None

    epochs_without_improvement = 0

    history = []

    print("\nStarting training...\n")

    start_time = time.time()

    for epoch in range(EPOCHS):

        train_loss, train_accuracy = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_accuracy = run_epoch(
            model,
            val_loader,
            criterion
        )

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f}"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy
        })

        if val_accuracy > best_accuracy:

            best_accuracy = val_accuracy

            best_state = copy.deepcopy(
                model.state_dict()
            )

            epochs_without_improvement = 0

            torch.save({
                "model_state_dict": best_state,
                "classes": train_data.classes,
                "class_to_idx": train_data.class_to_idx,
                "image_size": IMAGE_SIZE,
                "architecture": "mobilenet_v3_small"
            }, MODEL_PATH)

            print("Best model checkpoint saved.")

        else:

            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping triggered.")
            break

    elapsed = time.time() - start_time

    if best_state is None:
        raise RuntimeError("No model checkpoint was produced.")

    info = {
        "architecture": "mobilenet_v3_small",
        "classes": train_data.classes,
        "class_to_idx": train_data.class_to_idx,
        "image_size": IMAGE_SIZE,
        "best_validation_accuracy": best_accuracy,
        "training_seconds": elapsed,
        "epochs_completed": len(history),
        "device": str(DEVICE),
        "history": history
    }

    with INFO_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(info, file, indent=4)

    print("\n================================")
    print(" TRAINING COMPLETED")
    print("================================")

    print(
        f"Best validation accuracy: "
        f"{best_accuracy:.4f}"
    )

    print("Model:", MODEL_PATH)
    print("Metadata:", INFO_PATH)

    print(
        f"Training duration: {elapsed:.1f} seconds"
    )


if __name__ == "__main__":
    main()
