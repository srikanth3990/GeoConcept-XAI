
import rasterio
import numpy as np
import pandas as pd
from pathlib import Path

DATASET_PATH = Path(
    r"C:\GeoConcept-XAI\datasets\eurosat\EuroSAT_MS"
)

OUTPUT_PATH = Path(
    r"C:\GeoConcept-XAI\outputs\band_quality_report.csv"
)

# Analyze 10 images from each class
IMAGES_PER_CLASS = 10

band_data = {i: [] for i in range(1, 14)}

print("=" * 60)
print("       GEOCONCEPT-XAI SPECTRAL QUALITY ANALYSIS")
print("=" * 60)

for class_folder in sorted(DATASET_PATH.iterdir()):

    if not class_folder.is_dir():
        continue

    images = sorted(class_folder.glob("*.tif"))[
        :IMAGES_PER_CLASS
    ]

    print(f"\nAnalyzing: {class_folder.name}")

    for image_path in images:

        with rasterio.open(image_path) as src:

            image = src.read().astype(np.float32)

            if image.shape[0] != 13:
                print("Unexpected band count:", image_path)
                continue

            for i in range(13):
                band_data[i + 1].append(image[i].ravel())

# Generate band statistics
results = []

for band_number, arrays in band_data.items():

    if not arrays:
        continue

    values = np.concatenate(arrays)

    valid = values[np.isfinite(values)]

    if len(valid) == 0:
        continue

    results.append({
        "Band": band_number,
        "Minimum": np.min(valid),
        "Maximum": np.max(valid),
        "Mean": np.mean(valid),
        "Standard Deviation": np.std(valid),
        "Zero Percentage": np.mean(valid == 0) * 100,
        "NaN Count": np.isnan(values).sum(),
        "Infinite Count": np.isinf(values).sum(),
        "P2": np.percentile(valid, 2),
        "P98": np.percentile(valid, 98)
    })

df = pd.DataFrame(results)

print("\n\nSPECTRAL BAND QUALITY REPORT")
print(df.round(3).to_string(index=False))

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(OUTPUT_PATH, index=False)

print("\nReport saved successfully:")
print(OUTPUT_PATH)

print("\nQUALITY ANALYSIS COMPLETED!")
