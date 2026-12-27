
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralTransformer(nn.Module):

    def __init__(
        self,
        num_bands=13,
        num_classes=10,
        patch_size=8,
        embed_dim=128,
        num_heads=4,
        num_layers=2,
        dropout=0.1
    ):
        super().__init__()

        self.num_bands = num_bands
        self.patch_size = patch_size
        self.embed_dim = embed_dim

        self.band_embedding = nn.Linear(
            patch_size * patch_size,
            embed_dim
        )

        self.spectral_position = nn.Parameter(
            torch.randn(1, 1, num_bands, embed_dim) * 0.02
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.norm = nn.LayerNorm(embed_dim)

        self.patch_position = nn.Parameter(
            torch.randn(1, 64, embed_dim) * 0.02
        )

        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def extract_tokens(self, x):

        B = x.shape[0]

        patches = F.unfold(
            x,
            kernel_size=self.patch_size,
            stride=self.patch_size
        )

        patches = patches.transpose(1, 2)

        patches = patches.reshape(
            B, 64, self.num_bands,
            self.patch_size * self.patch_size
        )

        tokens = self.band_embedding(patches)
        tokens = tokens + self.spectral_position

        tokens = tokens.reshape(
            B * 64, self.num_bands, self.embed_dim
        )

        tokens = self.transformer(tokens)
        tokens = self.norm(tokens)

        # Aggregate spectral information
        tokens = tokens.mean(dim=1)

        # Preserve all spatial patch tokens
        tokens = tokens.reshape(B, 64, self.embed_dim)

        tokens = tokens + self.patch_position

        return tokens

    def forward(self, x):

        tokens = self.extract_tokens(x)

        features = tokens.mean(dim=1)

        predictions = self.classifier(features)

        return predictions, features
