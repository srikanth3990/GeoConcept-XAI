
import sys
import json
import time
import warnings

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore")

# ==================================================
# PROJECT PATHS
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "src" / "models"))
sys.path.insert(0, str(ROOT / "src" / "data"))

from geo_fusion import CrossAttentionFusion
from eurosat_dataset import EuroSATDataset

CSV_PATH = ROOT / "outputs" / "dataset_split.csv"

STATS_PATH = ROOT / "outputs" / "spectral_statistics.npz"

CHECKPOINT_PATH = (
    ROOT / "outputs" / "checkpoints" /
    "geo_fusion_full_best.pth"
)

REPORT_DIR = ROOT / "outputs" / "reports"
PLOT_DIR = ROOT / "outputs" / "plots"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# CONFIGURATION
# ==================================================

BATCH_SIZE = 4
NUM_CLASSES = 10
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cpu")

torch.set_num_threads(6)

print("\n" + "=" * 55)
print("       GEOCONCEPT-XAI MODEL EVALUATION")
print("=" * 55)

print("Device:", device)
print("Batch size:", BATCH_SIZE)

# ==================================================
# CHECK REQUIRED FILES
# ==================================================

required_files = [
    CSV_PATH,
    STATS_PATH,
    CHECKPOINT_PATH
]

for file_path in required_files:

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

print("\nAll required files found.")

# ==================================================
# LOAD TEST DATASET
# ==================================================

test_dataset = EuroSATDataset(
    CSV_PATH,
    STATS_PATH,
    split="test"
)

if len(test_dataset) == 0:
    raise ValueError(
        "Test dataset is empty. Check dataset_split.csv."
    )

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False
)

print("\nTest samples:", len(test_dataset))
print("Test batches:", len(test_loader))

# ==================================================
# CLASS NAMES
# ==================================================

class_mapping = (
    test_dataset.data[
        ["class_name", "label"]
    ]
    .drop_duplicates()
    .sort_values("label")
)

class_names = class_mapping["class_name"].tolist()

print("\nClass names:")

for index, name in enumerate(class_names):
    print(index, ":", name)

# ==================================================
# LOAD TRAINED MODEL
# ==================================================

print("\nLoading trained model...")

model = CrossAttentionFusion(
    num_classes=NUM_CLASSES,
    fusion_dim=256,
    num_heads=4
).to(device)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False
)

# Support common checkpoint formats
if "model_state_dict" in checkpoint:

    state_dict = checkpoint["model_state_dict"]

elif "state_dict" in checkpoint:

    state_dict = checkpoint["state_dict"]

elif "model" in checkpoint:

    state_dict = checkpoint["model"]

else:

    state_dict = checkpoint

model.load_state_dict(state_dict, strict=True)

model.eval()

print("Model loaded successfully.")

# ==================================================
# MODEL EVALUATION
# ==================================================

all_predictions = []
all_labels = []

total_loss = 0.0
total_samples = 0

criterion = torch.nn.CrossEntropyLoss()

start_time = time.time()

print("\nStarting test evaluation...\n")

with torch.inference_mode():

    for batch_index, (images, labels) in enumerate(
        test_loader
    ):

        images = images.to(device)
        labels = labels.to(device)

        predictions, features = model(images)

        loss = criterion(predictions, labels)

        predicted_classes = predictions.argmax(dim=1)

        all_predictions.extend(
            predicted_classes.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        if (
            (batch_index + 1) % 50 == 0
            or batch_index + 1 == len(test_loader)
        ):

            print(
                f"Batch {batch_index + 1}/"
                f"{len(test_loader)} completed"
            )

evaluation_time = time.time() - start_time

# ==================================================
# CALCULATE PERFORMANCE METRICS
# ==================================================

all_labels = np.array(all_labels)
all_predictions = np.array(all_predictions)

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

average_loss = total_loss / total_samples

# ==================================================
# PRINT RESULTS
# ==================================================

print("\n" + "=" * 55)
print("          FINAL TEST RESULTS")
print("=" * 55)

print(f"Test Loss       : {average_loss:.4f}")
print(f"Accuracy        : {accuracy * 100:.2f}%")
print(f"Precision       : {precision * 100:.2f}%")
print(f"Recall          : {recall * 100:.2f}%")
print(f"F1 Score        : {f1 * 100:.2f}%")

print(f"Evaluation Time : {evaluation_time:.2f} seconds")

# ==================================================
# CLASSIFICATION REPORT
# ==================================================

report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=class_names,
    zero_division=0,
    digits=4
)

print("\nCLASSIFICATION REPORT")
print("-" * 55)
print(report)

report_path = REPORT_DIR / "classification_report.txt"

with open(report_path, "w", encoding="utf-8") as file:
    file.write("GEOCONCEPT-XAI CLASSIFICATION REPORT\n\n")
    file.write(report)

# ==================================================
# CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(NUM_CLASSES))
)

plt.figure(figsize=(12, 10))

plt.imshow(cm, interpolation="nearest", cmap="Blues")

plt.title("GeoConcept-XAI Confusion Matrix")
plt.colorbar()

positions = np.arange(NUM_CLASSES)

plt.xticks(
    positions,
    class_names,
    rotation=45,
    ha="right"
)

plt.yticks(
    positions,
    class_names
)

threshold = cm.max() / 2 if cm.max() > 0 else 0

for i in range(NUM_CLASSES):

    for j in range(NUM_CLASSES):

        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color="white" if cm[i, j] > threshold else "black"
        )

plt.ylabel("Actual Class")
plt.xlabel("Predicted Class")

plt.tight_layout()

cm_path = PLOT_DIR / "confusion_matrix.png"

plt.savefig(
    cm_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==================================================
# SAVE METRICS
# ==================================================

metrics = {
    "test_loss": float(average_loss),
    "accuracy": float(accuracy),
    "precision_macro": float(precision),
    "recall_macro": float(recall),
    "f1_macro": float(f1),
    "evaluation_time_seconds": float(evaluation_time),
    "test_samples": int(total_samples)
}

metrics_path = REPORT_DIR / "evaluation_metrics.json"

with open(metrics_path, "w", encoding="utf-8") as file:

    json.dump(
        metrics,
        file,
        indent=4
    )

# ==================================================
# SAVE CLASS-WISE RESULTS
# ==================================================

class_results = []

for i, class_name in enumerate(class_names):

    class_results.append({
        "Class": class_name,
        "Correct Predictions": int(cm[i, i]),
        "Total Samples": int(cm[i].sum()),
        "Accuracy (%)": (
            float(cm[i, i] / cm[i].sum() * 100)
            if cm[i].sum() > 0 else 0.0
        )
    })

class_df = pd.DataFrame(class_results)

class_df.to_csv(
    REPORT_DIR / "class_wise_results.csv",
    index=False
)

# ==================================================
# SAVE SUMMARY
# ==================================================

summary_df = pd.DataFrame([metrics])

summary_df.to_csv(
    REPORT_DIR / "test_results.csv",
    index=False
)

# ==================================================
# FINAL OUTPUT
# ==================================================

print("\n" + "=" * 55)
print("       EVALUATION COMPLETED")
print("=" * 55)

print("\nGenerated files:")

print("1.", report_path)
print("2.", cm_path)
print("3.", metrics_path)
print("4.", REPORT_DIR / "class_wise_results.csv")
print("5.", REPORT_DIR / "test_results.csv")

print("\nGeoConcept-XAI evaluation completed successfully!")
