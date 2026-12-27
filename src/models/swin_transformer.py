
import torch
import torch.nn as nn
import timm


class SpatialSwinTransformer(nn.Module):

    def __init__(
        self,
        num_bands=13,
        num_classes=10,
        image_size=64
    ):

        super().__init__()

        self.backbone = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=False,
            in_chans=num_bands,
            num_classes=0,
            global_pool="",
            img_size=image_size
        )

        self.feature_dim = self.backbone.num_features

        self.classifier = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Linear(self.feature_dim, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

    def extract_tokens(self, x):

        features = self.backbone.forward_features(x)

        if features.ndim == 4:

            if features.shape[-1] == self.feature_dim:
                # NHWC
                tokens = features.reshape(
                    features.shape[0], -1, self.feature_dim
                )

            elif features.shape[1] == self.feature_dim:
                # NCHW
                tokens = features.flatten(2).transpose(1, 2)

            else:
                raise ValueError(
                    f"Unexpected shape: {features.shape}"
                )

        elif features.ndim == 3:
            tokens = features

        else:
            raise ValueError(
                f"Unsupported feature shape: {features.shape}"
            )

        return tokens

    def forward(self, x):

        tokens = self.extract_tokens(x)

        features = tokens.mean(dim=1)

        predictions = self.classifier(features)

        return predictions, features
