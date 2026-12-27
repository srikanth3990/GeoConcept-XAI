
import json
import rasterio
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split

# ---------------------------------------
# PATH CONFIGURATION
# ---------------------------------------

DATASET_PATH = Path(
    r"C:\GeoConcept-XAI\datasets\eurosat\EuroSAT_MS"
)

OUTPUT_PATH = Path(
    r"C:\GeoConcept-XAI\outputs"
)

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

# ---------------------------------------
# STEP 1: LOAD DATASET FILES
# ---------------------------------------

print("\nLoading EuroSAT dataset...")

classes = sorted([
    folder.name for folder in DATASET_PATH.iterdir()
    if folder.is_dir()
])

class_to_idx = {
    name: index for index, name in enumerate(classes)
}

records = []

for class_name in classes:

    class_path = DATASET_PATH / class_name

    images = sorted(class_path.glob("*.tif"))

    for image_path in images:

        records.append({
            "image_path": str(image_path),
            "class_name": class_name,
            "label": class_to_idx[class_name]
        })

df = pd.DataFrame(records)

print("Total images:", len(df))
print("Total classes:", len(classes))

# ---------------------------------------
# STEP 2: STRATIFIED DATASET SPLIT
# ---------------------------------------

print("\nSplitting dataset...")

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=RANDOM_SEED,
    stratify=df["label"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=RANDOM_SEED,
    stratify=temp_df["label"]
)

train_df = train_df.copy()
val_df = val_df.copy()
test_df = test_df.copy()

train_df["split"] = "train"
val_df["split"] = "validation"
test_df["split"] = "test"

# Save combined manifest
final_df = pd.concat(
    [train_df, val_df, test_df],
    ignore_index=True
)

final_df.to_csv(
    OUTPUT_PATH / "dataset_split.csv",
    index=False
)

with open(OUTPUT_PATH / "class_mapping.json", "w") as f:
    json.dump(class_to_idx, f, indent=4)

print("\nDataset split completed!")
print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))

print("\nClass distribution:")

print(
    final_df.groupby(
        ["class_name", "split"]
    ).size().unstack(fill_value=0)
)

# ---------------------------------------
# STEP 3: CALCULATE TRAINING STATISTICS
# ---------------------------------------

print("\nCalculating training spectral statistics...")

band_sum = np.zeros(13, dtype=np.float64)
band_squared_sum = np.zeros(13, dtype=np.float64)
band_count = np.zeros(13, dtype=np.int64)

for index, row in enumerate(
    train_df.itertuples(index=False), start=1
):

    with rasterio.open(row.image_path) as src:

        image = src.read().astype(np.float64)

    if image.shape[0] != 13:
        raise ValueError(
            f"Unexpected band count: {row.image_path}"
        )

    for band in range(13):

        values = image[band].ravel()
        values = values[np.isfinite(values)]

        band_sum[band] += np.sum(values)
        band_squared_sum[band] += np.sum(values ** 2)
        band_count[band] += len(values)

    if index % 1000 == 0:
        print(f"Processed {index}/{len(train_df)} images")

# Calculate mean and standard deviation
band_mean = band_sum / band_count

band_variance = (
    band_squared_sum / band_count
    - band_mean ** 2
)

band_std = np.sqrt(np.maximum(band_variance, 0))

# Protect against zero standard deviation
band_std[band_std == 0] = 1.0

# ---------------------------------------
# STEP 4: SAVE NORMALIZATION PARAMETERS
# ---------------------------------------

np.savez(
    OUTPUT_PATH / "spectral_statistics.npz",
    mean=band_mean,
    std=band_std
)

stats_df = pd.DataFrame({
    "Band": range(1, 14),
    "Mean": band_mean,
    "Standard_Deviation": band_std
})

stats_df.to_csv(
    OUTPUT_PATH / "spectral_statistics.csv",
    index=False
)

print("\nSPECTRAL NORMALIZATION STATISTICS")

print(stats_df.round(3).to_string(index=False))

print("\nAll preprocessing preparation completed!")

print("Output files saved in:", OUTPUT_PATH)
