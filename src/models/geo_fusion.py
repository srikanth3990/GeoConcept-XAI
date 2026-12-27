
import torch
import torch.nn as nn

from spectral_transformer import SpectralTransformer
from swin_transformer import SpatialSwinTransformer


class CrossAttentionFusion(nn.Module):

    def __init__(
        self,
        num_classes=10,
        fusion_dim=256,
        num_heads=4
    ):
        super().__init__()

        # Spectral feature extraction
        self.spectral_branch = SpectralTransformer()

        # Spatial feature extraction
        self.spatial_branch = SpatialSwinTransformer()

        # Feature dimension projections
        self.spectral_projection = nn.Linear(
            128, fusion_dim
        )

        self.spatial_projection = nn.Linear(
            768, fusion_dim
        )

        # Bidirectional cross-attention
        self.spectral_cross_attention = nn.MultiheadAttention(
            embed_dim=fusion_dim,
            num_heads=num_heads,
            batch_first=True
        )

        self.spatial_cross_attention = nn.MultiheadAttention(
            embed_dim=fusion_dim,
            num_heads=num_heads,
            batch_first=True
        )

        self.norm_spectral = nn.LayerNorm(fusion_dim)
        self.norm_spatial = nn.LayerNorm(fusion_dim)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim * 2, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        # Extract spectral and spatial tokens
        spectral_tokens = self.spectral_branch.extract_tokens(x)
        spatial_tokens = self.spatial_branch.extract_tokens(x)

        # Project into common feature dimension
        spectral_tokens = self.spectral_projection(
            spectral_tokens
        )

        spatial_tokens = self.spatial_projection(
            spatial_tokens
        )

        # Spectral queries attend to spatial features
        spectral_context, _ = self.spectral_cross_attention(
            query=spectral_tokens,
            key=spatial_tokens,
            value=spatial_tokens,
            need_weights=False
        )

        # Spatial queries attend to spectral features
        spatial_context, _ = self.spatial_cross_attention(
            query=spatial_tokens,
            key=spectral_tokens,
            value=spectral_tokens,
            need_weights=False
        )

        # Residual connections
        spectral_features = self.norm_spectral(
            spectral_tokens + spectral_context
        )

        spatial_features = self.norm_spatial(
            spatial_tokens + spatial_context
        )

        # Global aggregation
        spectral_features = spectral_features.mean(dim=1)
        spatial_features = spatial_features.mean(dim=1)

        # Feature fusion
        fused_features = torch.cat(
            [spectral_features, spatial_features],
            dim=1
        )

        # Classification
        predictions = self.classifier(fused_features)

        return predictions, fused_features
