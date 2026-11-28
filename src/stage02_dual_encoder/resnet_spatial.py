"""ResNet-18 spatial semantics encoder with frozen early stage and 64-dim bottleneck."""

import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class ResNetSpatialEncoder(nn.Module):
    """Spatial backbone freezing early generic edges and adapting deep lesion stages."""

    def __init__(
        self,
        out_dim: int = 64,
        pretrained: bool = False,
        freeze_early_stage: bool = True,
    ) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)

        if freeze_early_stage:
            for p in backbone.layer1.parameters():
                p.requires_grad = False

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.gap = backbone.avgpool
        self.bottleneck = nn.Sequential(
            nn.Linear(512, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.GELU(),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return spatial feature map prior to GAP for Grad-CAM++ attribution."""
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fmap = self.forward_features(x)
        pooled = self.gap(fmap).flatten(1)
        return self.bottleneck(pooled)
