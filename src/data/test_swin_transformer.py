
import sys
import torch

from pathlib import Path
from torch.utils.data import DataLoader

# Import paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.append(str(PROJECT_ROOT / "src" / "models"))

from eurosat_dataset import EuroSATDataset
from swin_transformer import SpatialSwinTransformer

# Dataset paths
CSV_PATH = r"C:\GeoConcept-XAI\outputs\dataset_split.csv"

STATS_PATH = r"C:\GeoConcept-XAI\outputs\spectral_statistics.npz"

# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# Load dataset
dataset = EuroSATDataset(
    CSV_PATH,
    STATS_PATH,
    split="train"
)

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=False,
    num_workers=0
)

# Create model
model = SpatialSwinTransformer(
    num_bands=13,
    num_classes=10,
    image_size=64
).to(device)

# Get sample batch
images, labels = next(iter(loader))

images = images.to(device)

model.eval()

with torch.no_grad():
    predictions, features = model(images)

print("\n" + "=" * 45)
print("       SWIN TRANSFORMER TEST")
print("=" * 45)

print("Input shape:", images.shape)
print("Prediction shape:", predictions.shape)
print("Feature shape:", features.shape)

print("Predicted classes:", predictions.argmax(dim=1))
print("Actual classes:", labels)

parameters = sum(
    p.numel() for p in model.parameters()
)

print("\nModel parameters:", parameters)

print("\nSWIN TRANSFORMER TEST SUCCESSFUL!")
