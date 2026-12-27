
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import Subset, DataLoader

# ============================================================
# GEOCONCEPT-XAI: 100 IMAGE EXPLAINABILITY EXPERIMENT
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

sys.path.append(str(ROOT / "src" / "models"))
sys.path.append(str(ROOT / "src" / "data"))

from geo_fusion import CrossAttentionFusion
from eurosat_dataset import EuroSATDataset


# ============================================================
# PATHS
# ============================================================

CSV_PATH = ROOT / "outputs" / "dataset_split.csv"

STATS_PATH = (
    ROOT / "outputs" / "spectral_statistics.npz"
)

CHECKPOINT_PATH = (
    ROOT / "outputs" / "checkpoints"
    / "geo_fusion_full_best.pth"
)

XAI_DIR = ROOT / "outputs" / "xai_100"

PLOT_DIR = XAI_DIR / "plots"
REPORT_DIR = XAI_DIR / "reports"
SPATIAL_DIR = XAI_DIR / "spatial_importance_samples"

for folder in [XAI_DIR, PLOT_DIR, REPORT_DIR, SPATIAL_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cpu")

NUM_IMAGES = 100
PATCH_SIZE = 8
IMAGE_SIZE = 64
NUM_BANDS = 13

# Number of modified images evaluated together.
# Reduce to 2 if your RAM becomes insufficient.
PERTURBATION_BATCH_SIZE = 4

SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

torch.set_num_threads(4)

BAND_NAMES = [
    "B01", "B02", "B03", "B04", "B05",
    "B06", "B07", "B08", "B8A", "B09",
    "B10", "B11", "B12"
]

print("=" * 65)
print("GEOCONCEPT-XAI 100 IMAGE EXPLAINABILITY EXPERIMENT")
print("=" * 65)

print("Device:", DEVICE)
print("Images requested:", NUM_IMAGES)
print("Perturbation batch size:", PERTURBATION_BATCH_SIZE)


# ============================================================
# VALIDATE FILES
# ============================================================

for path in [CSV_PATH, STATS_PATH, CHECKPOINT_PATH]:

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )


# ============================================================
# LOAD TEST DATASET
# ============================================================

print("\nLoading test dataset...")

dataset = EuroSATDataset(
    CSV_PATH,
    STATS_PATH,
    split="test"
)

if len(dataset) == 0:
    raise RuntimeError("Test dataset is empty.")

if len(dataset) < NUM_IMAGES:
    print(
        f"Warning: Only {len(dataset)} test samples available."
    )
    NUM_IMAGES = len(dataset)

generator = torch.Generator().manual_seed(SEED)

selected_indices = torch.randperm(
    len(dataset),
    generator=generator
)[:NUM_IMAGES].tolist()

print("Total test samples:", len(dataset))
print("Selected samples:", len(selected_indices))


# ============================================================
# CLASS MAPPING
# ============================================================

class_mapping_df = (
    dataset.data[
        ["label", "class_name"]
    ]
    .drop_duplicates()
)

label_to_name = {
    int(row["label"]): str(row["class_name"])
    for _, row in class_mapping_df.iterrows()
}

class_names = [
    label_to_name[key]
    for key in sorted(label_to_name)
]

print("\nClasses:", class_names)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

print("\nLoading trained model...")

model = CrossAttentionFusion(
    num_classes=10,
    fusion_dim=256,
    num_heads=4
).to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

if "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]

elif "state_dict" in checkpoint:
    state_dict = checkpoint["state_dict"]

else:
    state_dict = checkpoint

model.load_state_dict(state_dict)

model.eval()

print("Trained checkpoint loaded successfully!")


# ============================================================
# HELPER: MODEL PREDICTION
# ============================================================

def predict_batch(images):

    with torch.inference_mode():

        outputs, _ = model(images)

        probabilities = torch.softmax(
            outputs, dim=1
        )

    return probabilities


# ============================================================
# HELPER: BATCHED PERTURBATION EVALUATION
# ============================================================

def evaluate_perturbations(variants, target_class):

    """
    Evaluates modified images in small batches.

    variants:
        List of tensors with shape [1, 13, 64, 64]

    target_class:
        Class whose baseline confidence is being explained.
    """

    scores = []

    for start in range(
        0,
        len(variants),
        PERTURBATION_BATCH_SIZE
    ):

        batch_variants = variants[
            start:
            start + PERTURBATION_BATCH_SIZE
        ]

        batch = torch.cat(
            batch_variants,
            dim=0
        ).to(DEVICE)

        probabilities = predict_batch(batch)

        target_scores = probabilities[
            :, target_class
        ]

        scores.extend(
            target_scores.cpu().numpy().tolist()
        )

    return np.array(scores, dtype=np.float32)


# ============================================================
# STORAGE
# ============================================================

prediction_records = []
spectral_records = []
spatial_maps = []

correct_predictions = 0
total_confidence = 0.0

start_time = time.time()


# ============================================================
# MAIN 100 IMAGE EXPERIMENT
# ============================================================

for image_number, dataset_index in enumerate(
    selected_indices,
    start=1
):

    image_start = time.time()

    print(
        f"\nProcessing image {image_number}/{NUM_IMAGES}"
    )

    # --------------------------------------------------------
    # LOAD IMAGE
    # --------------------------------------------------------

    image, actual_label = dataset[dataset_index]

    image = image.unsqueeze(0).to(DEVICE)

    actual_label = int(actual_label.item())

    # --------------------------------------------------------
    # BASELINE PREDICTION
    # --------------------------------------------------------

    baseline_probabilities = predict_batch(image)

    predicted_label = int(
        baseline_probabilities.argmax(dim=1).item()
    )

    baseline_confidence = float(
        baseline_probabilities[
            0, predicted_label
        ].item()
    )

    prediction_correct = (
        predicted_label == actual_label
    )

    if prediction_correct:
        correct_predictions += 1

    total_confidence += baseline_confidence

    # --------------------------------------------------------
    # 1. SPECTRAL BAND IMPORTANCE
    # --------------------------------------------------------

    spectral_variants = []

    for band in range(NUM_BANDS):

        modified_image = image.clone()

        # Zero represents the normalized training mean.
        modified_image[:, band, :, :] = 0.0

        spectral_variants.append(modified_image)

    spectral_scores = evaluate_perturbations(
        spectral_variants,
        predicted_label
    )

    band_importance = (
        baseline_confidence - spectral_scores
    )

    for band_index in range(NUM_BANDS):

        spectral_records.append({

            "image_number": image_number,

            "dataset_index": dataset_index,

            "actual_class": label_to_name[actual_label],

            "predicted_class": label_to_name[predicted_label],

            "prediction_correct": prediction_correct,

            "baseline_confidence": baseline_confidence,

            "band": BAND_NAMES[band_index],

            "importance": float(
                band_importance[band_index]
            )

        })

    # --------------------------------------------------------
    # 2. SPATIAL OCCLUSION ANALYSIS
    # --------------------------------------------------------

    spatial_variants = []

    for row in range(8):

        for col in range(8):

            modified_image = image.clone()

            y1 = row * PATCH_SIZE
            y2 = y1 + PATCH_SIZE

            x1 = col * PATCH_SIZE
            x2 = x1 + PATCH_SIZE

            modified_image[
                :, :, y1:y2, x1:x2
            ] = 0.0

            spatial_variants.append(modified_image)

    spatial_scores = evaluate_perturbations(
        spatial_variants,
        predicted_label
    )

    spatial_map = (
        baseline_confidence - spatial_scores
    ).reshape(8, 8)

    spatial_maps.append(spatial_map)

    # --------------------------------------------------------
    # SAVE INDIVIDUAL SPATIAL MAP
    # --------------------------------------------------------

    heatmap_tensor = torch.tensor(
        spatial_map
    ).unsqueeze(0).unsqueeze(0)

    heatmap = F.interpolate(
        heatmap_tensor,
        size=(64, 64),
        mode="bilinear",
        align_corners=False
    ).squeeze().numpy()

    # Save the numerical map for later analysis.
    np.save(
        SPATIAL_DIR / f"spatial_map_{image_number:03d}.npy",
        heatmap
    )

    # --------------------------------------------------------
    # RGB VISUALIZATION
    # --------------------------------------------------------

    original = image[0].cpu().numpy()

    rgb = original[
        [3, 2, 1]
    ].transpose(1, 2, 0)

    rgb_display = np.zeros_like(rgb)

    for channel in range(3):

        values = rgb[:, :, channel]

        low = np.percentile(values, 2)
        high = np.percentile(values, 98)

        rgb_display[:, :, channel] = np.clip(
            (values - low) / (high - low + 1e-8),
            0,
            1
        )

    positive_heatmap = np.maximum(heatmap, 0)

    if positive_heatmap.max() > 0:

        positive_heatmap /= positive_heatmap.max()

    # Save individual visualizations for all 100 images.
    fig, axes = plt.subplots(
        1, 3, figsize=(12, 4)
    )

    axes[0].imshow(rgb_display)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(
        positive_heatmap,
        cmap="jet",
        vmin=0,
        vmax=1
    )

    axes[1].set_title("Spatial Importance")
    axes[1].axis("off")

    axes[2].imshow(rgb_display)

    axes[2].imshow(
        positive_heatmap,
        cmap="jet",
        alpha=0.45,
        vmin=0,
        vmax=1
    )

    axes[2].set_title("XAI Overlay")
    axes[2].axis("off")

    fig.suptitle(
        f"Image {image_number} | "
        f"Actual: {label_to_name[actual_label]} | "
        f"Predicted: {label_to_name[predicted_label]}"
    )

    plt.tight_layout()

    plt.savefig(
        SPATIAL_DIR / f"xai_image_{image_number:03d}.png",
        dpi=120,
        bbox_inches="tight"
    )

    plt.close(fig)

    # --------------------------------------------------------
    # PREDICTION RECORD
    # --------------------------------------------------------

    prediction_records.append({

        "image_number": image_number,

        "dataset_index": dataset_index,

        "actual_label": actual_label,

        "actual_class": label_to_name[actual_label],

        "predicted_label": predicted_label,

        "predicted_class": label_to_name[predicted_label],

        "confidence": round(
            baseline_confidence * 100, 4
        ),

        "prediction_correct": prediction_correct

    })

    elapsed = time.time() - image_start

    print(
        f"Actual: {label_to_name[actual_label]} | "
        f"Predicted: {label_to_name[predicted_label]} | "
        f"Confidence: {baseline_confidence * 100:.2f}%"
    )

    print(
        f"Image processing time: {elapsed:.2f} seconds"
    )


# ============================================================
# CONVERT RESULTS TO DATAFRAMES
# ============================================================

print("\nAggregating experiment results...")

prediction_df = pd.DataFrame(prediction_records)

spectral_df = pd.DataFrame(spectral_records)

spatial_array = np.stack(
    spatial_maps,
    axis=0
)

# ============================================================
# 3. OVERALL SPECTRAL IMPORTANCE
# ============================================================

overall_band_df = (
    spectral_df
    .groupby("band")["importance"]
    .agg(["mean", "std", "median"])
    .reset_index()
)

overall_band_df = overall_band_df.rename(
    columns={
        "band": "Band",
        "mean": "Mean_Importance",
        "std": "Std_Importance",
        "median": "Median_Importance"
    }
)

overall_band_df = overall_band_df.sort_values(
    "Mean_Importance",
    ascending=False
)

overall_band_df.to_csv(
    REPORT_DIR / "overall_band_importance.csv",
    index=False
)


# ============================================================
# 4. CLASS-WISE SPECTRAL IMPORTANCE
# ============================================================

class_band_df = (
    spectral_df
    .groupby(
        ["actual_class", "band"]
    )["importance"]
    .mean()
    .reset_index()
)

class_band_df.to_csv(
    REPORT_DIR / "class_wise_band_importance.csv",
    index=False
)


# ============================================================
# 5. OVERALL SPATIAL IMPORTANCE
# ============================================================

mean_spatial_map = spatial_array.mean(axis=0)

mean_spatial_heatmap = F.interpolate(
    torch.tensor(
        mean_spatial_map
    ).unsqueeze(0).unsqueeze(0),
    size=(64, 64),
    mode="bilinear",
    align_corners=False
).squeeze().numpy()

np.save(
    REPORT_DIR / "overall_spatial_importance.npy",
    mean_spatial_map
)


# ============================================================
# 6. CLASS-WISE SPATIAL IMPORTANCE
# ============================================================

class_spatial_results = {}

for class_name in class_names:

    class_indices = [
        i for i, record in enumerate(prediction_records)
        if record["actual_class"] == class_name
    ]

    if not class_indices:
        continue

    class_spatial_results[class_name] = (
        spatial_array[class_indices].mean(axis=0)
    )

np.savez_compressed(
    REPORT_DIR / "class_wise_spatial_importance.npz",
    **class_spatial_results
)


# ============================================================
# 7. OVERALL SPECTRAL IMPORTANCE PLOT
# ============================================================

plt.figure(figsize=(12, 6))

plt.bar(
    overall_band_df["Band"],
    overall_band_df["Mean_Importance"],
    yerr=overall_band_df["Std_Importance"].fillna(0),
    capsize=3
)

plt.axhline(0, color="black", linewidth=0.8)

plt.title(
    "GeoConcept-XAI: Mean Spectral Band Importance (100 Images)"
)

plt.xlabel("Sentinel-2 Spectral Bands")
plt.ylabel("Mean Confidence Reduction")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "overall_band_importance_100.png",
    dpi=300
)

plt.close()


# ============================================================
# 8. CLASS-WISE SPECTRAL IMPORTANCE PLOT
# ============================================================

class_pivot = class_band_df.pivot(
    index="actual_class",
    columns="band",
    values="importance"
)

class_pivot = class_pivot.reindex(
    columns=BAND_NAMES
)

plt.figure(figsize=(15, 8))

plt.imshow(
    class_pivot.fillna(0).values,
    aspect="auto",
    cmap="coolwarm"
)

plt.colorbar(
    label="Mean Confidence Reduction"
)

plt.xticks(
    range(len(BAND_NAMES)),
    BAND_NAMES
)

plt.yticks(
    range(len(class_pivot.index)),
    class_pivot.index
)

plt.title(
    "Class-wise Spectral Band Importance"
)

plt.xlabel("Spectral Bands")
plt.ylabel("Actual Land-Cover Class")

plt.tight_layout()

plt.savefig(
    PLOT_DIR / "class_wise_band_importance.png",
    dpi=300
)

plt.close()


# ============================================================
# 9. OVERALL SPATIAL IMPORTANCE PLOT
# ============================================================

plt.figure(figsize=(8, 7))

plt.imshow(
    mean_spatial_heatmap,
    cmap="jet"
)

plt.colorbar(
    label="Mean Confidence Reduction"
)

plt.title(
    "Average Spatial Importance Across 100 Images"
)

plt.axis("off")
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "overall_spatial_importance_100.png",
    dpi=300
)

plt.close()


# ============================================================
# 10. CLASS-WISE SPATIAL PLOTS
# ============================================================

fig, axes = plt.subplots(
    2, 5,
    figsize=(17, 8)
)

for class_index, class_name in enumerate(class_names):

    ax = axes.flatten()[class_index]

    if class_name in class_spatial_results:

        class_map = F.interpolate(
            torch.tensor(
                class_spatial_results[class_name]
            ).unsqueeze(0).unsqueeze(0),
            size=(64, 64),
            mode="bilinear",
            align_corners=False
        ).squeeze().numpy()

        ax.imshow(
            class_map,
            cmap="jet"
        )

    ax.set_title(class_name)
    ax.axis("off")

plt.suptitle(
    "Class-wise Average Spatial Importance"
)

plt.tight_layout()

plt.savefig(
    PLOT_DIR / "class_wise_spatial_importance.png",
    dpi=300
)

plt.close()


# ============================================================
# 11. SAVE PREDICTIONS
# ============================================================

prediction_df.to_csv(
    REPORT_DIR / "predictions_100.csv",
    index=False
)


# ============================================================
# 12. EXPERIMENT SUMMARY
# ============================================================

total_time = time.time() - start_time

accuracy = (
    correct_predictions / NUM_IMAGES
) * 100

average_confidence = (
    total_confidence / NUM_IMAGES
) * 100

class_distribution = (
    prediction_df["actual_class"]
    .value_counts()
    .to_dict()
)

class_accuracy = {}

for class_name in class_names:

    class_data = prediction_df[
        prediction_df["actual_class"] == class_name
    ]

    if len(class_data) > 0:

        class_accuracy[class_name] = round(
            100 * class_data["prediction_correct"].mean(),
            2
        )

most_important_band = overall_band_df.iloc[0]

least_important_band = overall_band_df.iloc[-1]

summary = {

    "experiment": "GeoConcept-XAI 100 Image Explainability",

    "number_of_images": NUM_IMAGES,

    "test_dataset_size": len(dataset),

    "checkpoint": str(CHECKPOINT_PATH),

    "device": str(DEVICE),

    "random_seed": SEED,

    "accuracy_on_selected_images": round(accuracy, 2),

    "average_prediction_confidence": round(
        average_confidence, 2
    ),

    "correct_predictions": correct_predictions,

    "incorrect_predictions": NUM_IMAGES - correct_predictions,

    "most_important_band": str(
        most_important_band["Band"]
    ),

    "most_important_band_mean_score": float(
        most_important_band["Mean_Importance"]
    ),

    "least_important_band": str(
        least_important_band["Band"]
    ),

    "class_distribution": class_distribution,

    "class_wise_accuracy": class_accuracy,

    "total_experiment_time_seconds": round(
        total_time, 2
    ),

    "average_time_per_image_seconds": round(
        total_time / NUM_IMAGES, 2
    ),

    "mean_spatial_importance": float(
        spatial_array.mean()
    )

}

with open(
    REPORT_DIR / "summary_100_images.json",
    "w"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ============================================================
# 13. SAVE TEXT REPORT
# ============================================================

with open(
    REPORT_DIR / "xai_experiment_report.txt",
    "w"
) as file:

    file.write(
        "GEOCONCEPT-XAI 100 IMAGE EXPLAINABILITY REPORT\n"
    )

    file.write("=" * 60 + "\n\n")

    file.write(f"Images analysed: {NUM_IMAGES}\n")

    file.write(f"Test dataset size: {len(dataset)}\n")

    file.write(
        f"Accuracy on selected images: {accuracy:.2f}%\n"
    )

    file.write(
        f"Average prediction confidence: {average_confidence:.2f}%\n"
    )

    file.write(
        f"Correct predictions: {correct_predictions}\n"
    )

    file.write(
        f"Incorrect predictions: {NUM_IMAGES - correct_predictions}\n"
    )

    file.write(
        f"Most important band: {most_important_band['Band']}\n"
    )

    file.write(
        f"Least important band: {least_important_band['Band']}\n\n"
    )

    file.write("CLASS-WISE ACCURACY\n")
    file.write("-" * 40 + "\n")

    for class_name, score in class_accuracy.items():

        file.write(
            f"{class_name}: {score:.2f}%\n"
        )

    file.write("\nOVERALL SPECTRAL IMPORTANCE\n")
    file.write("-" * 40 + "\n")

    file.write(
        overall_band_df.to_string(index=False)
    )

    file.write("\n\nEXPERIMENT TIME\n")
    file.write("-" * 40 + "\n")

    file.write(
        f"Total time: {total_time:.2f} seconds\n"
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 65)
print("GEOCONCEPT-XAI 100 IMAGE EXPERIMENT COMPLETED")
print("=" * 65)

print("\nEXPERIMENT RESULTS")
print("-" * 45)

print("Images analysed:", NUM_IMAGES)

print(f"Accuracy on selected images: {accuracy:.2f}%")

print(
    f"Average confidence: {average_confidence:.2f}%"
)

print("Correct predictions:", correct_predictions)

print(
    "Incorrect predictions:",
    NUM_IMAGES - correct_predictions
)

print(
    "Most important spectral band:",
    most_important_band["Band"]
)

print(
    "Total experiment time:",
    round(total_time, 2),
    "seconds"
)

print("\nGENERATED OUTPUTS")
print("-" * 45)

print("1. predictions_100.csv")
print("2. overall_band_importance.csv")
print("3. class_wise_band_importance.csv")
print("4. overall_spatial_importance.npy")
print("5. class_wise_spatial_importance.npz")
print("6. summary_100_images.json")
print("7. xai_experiment_report.txt")

print("\nGENERATED PLOTS")
print("-" * 45)

print("1. overall_band_importance_100.png")
print("2. class_wise_band_importance.png")
print("3. overall_spatial_importance_100.png")
print("4. class_wise_spatial_importance.png")

print("\nIndividual spatial explanations:")
print(SPATIAL_DIR)

print("\nOutput directory:")
print(XAI_DIR)

print("\n100 IMAGE XAI EXPERIMENT SUCCESSFUL!")
