
import os
import sys
import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "src" / "models"))
sys.path.insert(0, str(ROOT / "src" / "data"))

from geo_fusion import CrossAttentionFusion
from eurosat_dataset import EuroSATDataset

CSV_PATH = ROOT / "outputs" / "dataset_split.csv"
STATS_PATH = ROOT / "outputs" / "spectral_statistics.npz"

OUTPUT_DIR = ROOT / "outputs"

CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
REPORT_DIR = OUTPUT_DIR / "reports"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CPU TRAINING CONFIGURATION
# ============================================================

SEED = 42

DEVICE = torch.device("cpu")

CPU_THREADS = 6

BATCH_SIZE = 2

FULL_EPOCHS = 10

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 0.01

GRADIENT_CLIP = 1.0

EARLY_STOPPING_PATIENCE = 3

LOG_EVERY = 100

# Full dataset training only
RUN_MODE = "full"


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(CPU_THREADS)
torch.set_num_interop_threads(1)

print("=" * 65)
print("             GEOCONCEPT-XAI FULL TRAINING")
print("=" * 65)

print("Training device:", DEVICE)
print("CPU threads:", torch.get_num_threads())
print("PyTorch version:", torch.__version__)
print("Training mode:", RUN_MODE)
print("Batch size:", BATCH_SIZE)
print("Maximum epochs:", FULL_EPOCHS)


# ============================================================
# 4. VERIFY FILES
# ============================================================

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"Dataset CSV not found: {CSV_PATH}"
    )

if not STATS_PATH.exists():
    raise FileNotFoundError(
        f"Spectral statistics not found: {STATS_PATH}"
    )


# ============================================================
# 5. LOAD DATASETS
# ============================================================

print("\nLoading EuroSAT datasets...")

train_dataset = EuroSATDataset(
    CSV_PATH,
    STATS_PATH,
    split="train"
)

val_dataset = EuroSATDataset(
    CSV_PATH,
    STATS_PATH,
    split="validation"
)

if len(train_dataset) == 0:
    raise ValueError("Training dataset is empty.")

if len(val_dataset) == 0:
    raise ValueError("Validation dataset is empty.")

print("\nDATASET INFORMATION")
print("-" * 45)

print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Total images:", len(train_dataset) + len(val_dataset))


# ============================================================
# 6. DATA LOADERS
# ============================================================

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=False,
    drop_last=False,
    generator=generator
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False,
    drop_last=False
)

print("\nDATALOADER INFORMATION")
print("-" * 45)

print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))


# ============================================================
# 7. INITIALIZE GEO-FUSION MODEL
# ============================================================

print("\nInitializing Geo-Fusion model...")

model = CrossAttentionFusion(
    num_classes=10,
    fusion_dim=256,
    num_heads=4
).to(DEVICE)

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

trainable_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("Total parameters:", f"{total_parameters:,}")
print("Trainable parameters:", f"{trainable_parameters:,}")


# ============================================================
# 8. LOSS, OPTIMIZER AND SCHEDULER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=1
)


# ============================================================
# 9. CHECKPOINT PATHS
# ============================================================

# IMPORTANT:
# Never use the benchmark checkpoint for full training.

LATEST_CHECKPOINT = (
    CHECKPOINT_DIR / "geo_fusion_full_latest.pth"
)

BEST_CHECKPOINT = (
    CHECKPOINT_DIR / "geo_fusion_full_best.pth"
)

HISTORY_PATH = (
    REPORT_DIR / "training_history.csv"
)

print("\nCHECKPOINT CONFIGURATION")
print("-" * 45)

print("Latest:", LATEST_CHECKPOINT)
print("Best:", BEST_CHECKPOINT)

start_epoch = 0

best_val_accuracy = 0.0
best_val_loss = float("inf")

epochs_without_improvement = 0


# ============================================================
# 10. RESUME FULL TRAINING
# ============================================================

if LATEST_CHECKPOINT.exists():

    print("\nPrevious full-training checkpoint found.")

    checkpoint = torch.load(
        LATEST_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    if "scheduler_state_dict" in checkpoint:

        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

    start_epoch = int(checkpoint["epoch"])

    best_val_accuracy = checkpoint.get(
        "best_val_accuracy", 0.0
    )

    best_val_loss = checkpoint.get(
        "best_val_loss", float("inf")
    )

    epochs_without_improvement = checkpoint.get(
        "epochs_without_improvement", 0
    )

    print("Checkpoint loaded successfully.")
    print("Completed epochs:", start_epoch)

else:

    print("\nNo full-training checkpoint found.")
    print("Starting a new full-training experiment.")

# Load previous history when resuming.

if HISTORY_PATH.exists():

    history = pd.read_csv(
        HISTORY_PATH
    ).to_dict("records")

else:

    history = []

if start_epoch >= FULL_EPOCHS:

    raise RuntimeError(
        "\nThe configured training epochs are already completed.\n"
        "Increase FULL_EPOCHS to continue training."
    )


# ============================================================
# 11. TRAINING LOOP
# ============================================================

print("\n" + "=" * 65)
print("                 STARTING FULL TRAINING")
print("=" * 65)

print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))

print(
    f"Starting from epoch {start_epoch + 1} "
    f"to {FULL_EPOCHS}"
)

overall_start = time.perf_counter()

for epoch in range(start_epoch, FULL_EPOCHS):

    epoch_start = time.perf_counter()

    print("\n" + "=" * 65)
    print(f"EPOCH {epoch + 1}/{FULL_EPOCHS}")
    print("=" * 65)

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    model.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for batch_idx, (images, labels) in enumerate(train_loader):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        predictions, features = model(images)

        loss = criterion(
            predictions,
            labels
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRADIENT_CLIP
        )

        optimizer.step()

        current_batch_size = labels.size(0)

        train_loss += (
            loss.item() * current_batch_size
        )

        predicted_classes = predictions.argmax(dim=1)

        train_correct += (
            predicted_classes == labels
        ).sum().item()

        train_total += current_batch_size

        # Display progress periodically.

        if (
            (batch_idx + 1) % LOG_EVERY == 0
            or batch_idx + 1 == len(train_loader)
        ):

            current_accuracy = (
                100.0 * train_correct / train_total
            )

            print(
                f"Training Batch "
                f"{batch_idx + 1}/{len(train_loader)}"
                f" | Loss: {loss.item():.4f}"
                f" | Accuracy: {current_accuracy:.2f}%"
            )

    train_loss /= train_total

    train_accuracy = (
        100.0 * train_correct / train_total
    )


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    print("\nRunning validation...")

    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.inference_mode():

        for batch_idx, (images, labels) in enumerate(val_loader):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            predictions, features = model(images)

            loss = criterion(
                predictions,
                labels
            )

            current_batch_size = labels.size(0)

            val_loss += (
                loss.item() * current_batch_size
            )

            predicted_classes = predictions.argmax(dim=1)

            val_correct += (
                predicted_classes == labels
            ).sum().item()

            val_total += current_batch_size

    val_loss /= val_total

    val_accuracy = (
        100.0 * val_correct / val_total
    )

    scheduler.step(val_loss)

    current_lr = optimizer.param_groups[0]["lr"]

    epoch_time = (
        time.perf_counter() - epoch_start
    )


    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    print("\nEPOCH RESULTS")
    print("-" * 45)

    print(f"Training Loss: {train_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")

    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    print(f"Learning Rate: {current_lr:.8f}")
    print(f"Epoch Time: {epoch_time / 60:.2f} minutes")


    # --------------------------------------------------------
    # UPDATE BEST MODEL
    # --------------------------------------------------------

    improved = (
        val_accuracy > best_val_accuracy
    )

    if improved:

        best_val_accuracy = val_accuracy
        best_val_loss = val_loss

        epochs_without_improvement = 0

        print("\nNew best validation accuracy!")

    else:

        epochs_without_improvement += 1


    # --------------------------------------------------------
    # SAVE TRAINING HISTORY
    # --------------------------------------------------------

    history.append({

        "epoch": epoch + 1,

        "training_loss": train_loss,

        "training_accuracy": train_accuracy,

        "validation_loss": val_loss,

        "validation_accuracy": val_accuracy,

        "learning_rate": current_lr,

        "epoch_time_minutes": epoch_time / 60

    })

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        HISTORY_PATH,
        index=False
    )


    # --------------------------------------------------------
    # CREATE CHECKPOINT
    # --------------------------------------------------------

    checkpoint_data = {

        "epoch": epoch + 1,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "best_val_accuracy": best_val_accuracy,

        "best_val_loss": best_val_loss,

        "epochs_without_improvement": (
            epochs_without_improvement
        ),

        "training_loss": train_loss,

        "training_accuracy": train_accuracy,

        "validation_loss": val_loss,

        "validation_accuracy": val_accuracy,

        "class_mapping": train_dataset.data[
            ["class_name", "label"]
        ].drop_duplicates().to_dict("records")

    }

    # Save latest checkpoint atomically.

    temporary_latest = (
        CHECKPOINT_DIR / "geo_fusion_full_latest.tmp"
    )

    torch.save(
        checkpoint_data,
        temporary_latest
    )

    os.replace(
        temporary_latest,
        LATEST_CHECKPOINT
    )

    # Save best checkpoint separately.

    if improved:

        temporary_best = (
            CHECKPOINT_DIR / "geo_fusion_full_best.tmp"
        )

        torch.save(
            checkpoint_data,
            temporary_best
        )

        os.replace(
            temporary_best,
            BEST_CHECKPOINT
        )

    print("\nCHECKPOINT STATUS")
    print("-" * 45)

    print("Latest checkpoint saved.")
    print("Best validation accuracy:", f"{best_val_accuracy:.2f}%")

    print("History saved:", HISTORY_PATH)


    # --------------------------------------------------------
    # EARLY STOPPING
    # --------------------------------------------------------

    if (
        epochs_without_improvement
        >= EARLY_STOPPING_PATIENCE
    ):

        print("\nEarly stopping activated.")

        print(
            "No validation accuracy improvement for "
            f"{EARLY_STOPPING_PATIENCE} epochs."
        )

        break


# ============================================================
# 12. FINAL TRAINING SUMMARY
# ============================================================

total_time = (
    time.perf_counter() - overall_start
)

print("\n" + "=" * 65)
print("             GEOCONCEPT-XAI TRAINING COMPLETED")
print("=" * 65)

print("Training mode:", RUN_MODE)

print(
    "Total training time:",
    f"{total_time / 60:.2f} minutes"
)

print(
    "Best validation accuracy:",
    f"{best_val_accuracy:.2f}%"
)

print(
    "Best validation loss:",
    f"{best_val_loss:.4f}"
)

print("\nGENERATED FILES")
print("-" * 45)

print("Latest checkpoint:")
print(LATEST_CHECKPOINT)

print("\nBest checkpoint:")
print(BEST_CHECKPOINT)

print("\nTraining history:")
print(HISTORY_PATH)

print("\nFULL DATASET TRAINING FINISHED SUCCESSFULLY!")
