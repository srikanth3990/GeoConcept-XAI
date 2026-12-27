
import sys
import torch

from pathlib import Path
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.append(
    str(PROJECT_ROOT / "src" / "models")
)

from eurosat_dataset import EuroSATDataset
from geo_fusion import CrossAttentionFusion


CSV_PATH = r"C:\GeoConcept-XAI\outputs\dataset_split.csv"

STATS_PATH = r"C:\GeoConcept-XAI\outputs\spectral_statistics.npz"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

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

model = CrossAttentionFusion(
    num_classes=10,
    fusion_dim=256,
    num_heads=4
).to(device)

images, labels = next(iter(loader))

images = images.to(device)

model.eval()

with torch.no_grad():
    predictions, fused_features = model(images)

print("\n" + "=" * 50)
print("       GEO FUSION MODEL TEST")
print("=" * 50)

print("Input shape:", images.shape)

print("Prediction shape:", predictions.shape)

print("Fused feature shape:", fused_features.shape)

print("Predicted classes:", predictions.argmax(dim=1))

print("Actual classes:", labels)

print(
    "\nTotal parameters:",
    sum(p.numel() for p in model.parameters())
)

print("\nGEO FUSION TEST SUCCESSFUL!")
