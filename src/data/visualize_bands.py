
import rasterio
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Dataset path
DATASET_PATH = Path(
    r"C:\GeoConcept-XAI\datasets\eurosat\EuroSAT_MS"
)

# Select one sample image
IMAGE_PATH = DATASET_PATH / "AnnualCrop" / "AnnualCrop_1.tif"

# Read satellite image
with rasterio.open(IMAGE_PATH) as src:
    image = src.read()

    print("=" * 50)
    print("       SATELLITE IMAGE VISUALIZATION")
    print("=" * 50)

    print("Image:", IMAGE_PATH.name)
    print("Shape:", image.shape)
    print("Bands:", src.count)
    print("Data type:", image.dtype)
    print("Band descriptions:", src.descriptions)

# Check image dimensions
if image.shape[0] != 13:
    raise ValueError("Expected 13 spectral bands!")

# Convert to float for visualization
image = image.astype(np.float32)

# Normalize image using percentile stretching
def normalize_band(band):
    low = np.percentile(band, 2)
    high = np.percentile(band, 98)

    if high <= low:
        return np.zeros_like(band)

    return np.clip((band - low) / (high - low), 0, 1)


# ------------------------------------------------
# 1. RGB COMPOSITE
# ------------------------------------------------

# Standard wavelength-ordered EuroSAT MS:
# Band 4 = Red (B04)
# Band 3 = Green (B03)
# Band 2 = Blue (B02)

rgb = np.stack([
    normalize_band(image[3]),
    normalize_band(image[2]),
    normalize_band(image[1])
], axis=-1)

plt.figure(figsize=(7, 6))
plt.imshow(rgb)
plt.title("EuroSAT Multispectral RGB Composite")
plt.axis("off")
plt.tight_layout()
plt.show()


# ------------------------------------------------
# 2. DISPLAY ALL 13 SPECTRAL BANDS
# ------------------------------------------------

fig, axes = plt.subplots(4, 4, figsize=(13, 12))

for i, ax in enumerate(axes.flat):

    if i < 13:
        ax.imshow(
            normalize_band(image[i]),
            cmap="viridis"
        )
        ax.set_title(f"Band {i + 1}")
        ax.axis("off")
    else:
        ax.axis("off")

plt.suptitle(
    "Individual Visualization of 13 Spectral Bands",
    fontsize=15
)

plt.tight_layout()
plt.show()


# ------------------------------------------------
# 3. SPECTRAL INTENSITY DISTRIBUTION
# ------------------------------------------------

mean_values = [
    np.mean(image[i]) for i in range(13)
]

plt.figure(figsize=(10, 5))

plt.plot(
    range(1, 14),
    mean_values,
    marker="o"
)

plt.title("Mean Spectral Intensity Across 13 Bands")
plt.xlabel("Band Number")
plt.ylabel("Mean Pixel Intensity")
plt.xticks(range(1, 14))
plt.grid(True)

plt.tight_layout()
plt.show()


# ------------------------------------------------
# 4. IMAGE QUALITY CHECK
# ------------------------------------------------

print("\nIMAGE QUALITY REPORT")
print("-" * 40)

print("Minimum pixel value:", np.min(image))
print("Maximum pixel value:", np.max(image))
print("Mean pixel value:", np.mean(image))
print("Missing / NaN values:", np.isnan(image).sum())
print("Infinite values:", np.isinf(image).sum())
print("Zero values:", np.sum(image == 0))

print("\nVISUALIZATION COMPLETED!")
