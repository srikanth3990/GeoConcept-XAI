
import numpy as np
import pandas as pd
import rasterio
import torch

from torch.utils.data import Dataset
from pathlib import Path


class EuroSATDataset(Dataset):

    def __init__(
        self,
        csv_path,
        statistics_path,
        split="train"
    ):

        self.data = pd.read_csv(csv_path)

        self.data = self.data[
            self.data["split"] == split
        ].reset_index(drop=True)

        stats = np.load(statistics_path)

        self.mean = stats["mean"].astype(np.float32)
        self.std = stats["std"].astype(np.float32)

        print(f"{split} dataset loaded: {len(self.data)} images")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = row["image_path"]
        label = int(row["label"])

        # Read multispectral image
        with rasterio.open(image_path) as src:
            image = src.read().astype(np.float32)

        if image.shape != (13, 64, 64):
            raise ValueError(
                f"Unexpected image shape: {image.shape}"
            )

        # Replace invalid pixel values
        image = np.nan_to_num(
            image,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        # Normalize each spectral band
        image = (
            image - self.mean[:, None, None]
        ) / self.std[:, None, None]

        # Convert to PyTorch tensor
        image = torch.from_numpy(
            np.ascontiguousarray(image)
        ).float()

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        return image, label
