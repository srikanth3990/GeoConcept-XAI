
import torch

from torch.utils.data import DataLoader
from eurosat_dataset import EuroSATDataset

# File paths
CSV_PATH = (
    r"C:\GeoConcept-XAI\outputs\dataset_split.csv"
)

STATS_PATH = (
    r"C:\GeoConcept-XAI\outputs\spectral_statistics.npz"
)

# Load datasets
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

test_dataset = EuroSATDataset(
    CSV_PATH,
    STATS_PATH,
    split="test"
)

# Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)

# Test one batch
images, labels = next(iter(train_loader))

print("\n" + "=" * 45)
print("       PYTORCH DATALOADER TEST")
print("=" * 45)

print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("Testing samples:", len(test_dataset))

print("\nBatch information:")
print("Image shape:", images.shape)
print("Label shape:", labels.shape)
print("Image data type:", images.dtype)
print("Label data type:", labels.dtype)

print("\nNormalized image statistics:")
print("Mean:", images.mean().item())
print("Standard deviation:", images.std().item())

print("\nUnique labels:", torch.unique(labels))

print("\nDATALOADER TEST COMPLETED!")
