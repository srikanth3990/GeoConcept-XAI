
import os
import rasterio
from pathlib import Path

# Exact EuroSAT MS dataset location
DATASET_PATH = Path(
    r"C:\GeoConcept-XAI\datasets\eurosat\EuroSAT_MS"
)

print("=" * 50)
print("       GEOCONCEPT-XAI DATASET EXPLORATION")
print("=" * 50)

# Check dataset folder
if not DATASET_PATH.exists():
    print("ERROR: Dataset folder not found!")
    exit()

classes = sorted([
    folder for folder in DATASET_PATH.iterdir()
    if folder.is_dir()
])

print("\nTotal Classes:", len(classes))

total_images = 0

for class_folder in classes:

    tif_files = list(class_folder.glob("*.tif"))
    tif_files += list(class_folder.glob("*.tiff"))

    count = len(tif_files)
    total_images += count

    print(f"{class_folder.name}: {count} images")

print("\nTotal Images:", total_images)

# Inspect one sample image
print("\n--- SAMPLE IMAGE INFORMATION ---")

sample_files = list(DATASET_PATH.rglob("*.tif"))

if sample_files:

    sample_image = sample_files[0]

    with rasterio.open(sample_image) as src:

        print("Image:", sample_image.name)
        print("Dimensions:", src.width, "x", src.height)
        print("Number of bands:", src.count)
        print("Data type:", src.dtypes)
        print("Coordinate system:", src.crs)

        if src.count == 13:
            print("\nSUCCESS: 13-band multispectral image verified!")
        else:
            print("\nWARNING: Expected 13 bands.")

else:
    print("No TIFF images found!")

print("\nDataset exploration completed!")
