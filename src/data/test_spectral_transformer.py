
import sys
import torch

from pathlib import Path
from torch.utils.data import DataLoader

# Add model directory
MODEL_PATH = Path(__file__).resolve().parents[1] / "models"
sys.path.append(str(MODEL_PATH))

from eurosat_dataset import EuroSATDataset
from spectral_transformer import SpectralTransformer

# Dataset paths
CSV_PATH = r"C:\GeoConcept-XAI\outputs\dataset_split.csv"

STATS_PATH = r"C:\GeoConcept-XAI\outputs\spectral_statistics.npz"

# Device selection
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# Load training dataset
dataset = EuroSATDataset(
    CSV_PATH,
    STATS_PATH,
    split="train"
)

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True,
    num_workers=0
)

# Create model
model = SpectralTransformer(
    num_bands=13,
    num_classes=10,
    patch_size=8,
    embed_dim=128,
    num_heads=4,
    num_layers=2
).to(device)

# Get sample batch
images, labels = next(iter(loader))

images = images.to(device)

# Forward pass
model.eval()

with torch.no_grad():
    predictions, features = model(images)

print("\n" + "=" * 45)
print("     SPECTRAL TRANSFORMER TEST")
print("=" * 45)

print("Input shape:", images.shape)
print("Prediction shape:", predictions.shape)
print("Feature shape:", features.shape)

print("Predicted classes:", predictions.argmax(dim=1))
print("Actual classes:", labels)

print("\nModel parameters:",
      sum(p.numel() for p in model.parameters()))

print("\nSPECTRAL TRANSFORMER TEST SUCCESSFUL!")
