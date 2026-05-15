"""
src/models.py
Backbone definitions: ResNet-50, EfficientNetV2-M, ConvNeXt-Base (dilated).
Each model returns both class logits and an embedding vector (for triplet loss).
"""

import torch
import torch.nn as nn
import torchvision.models as tv_models
import timm


class FlowersModel(nn.Module):
    """
    Unified wrapper that provides:
        - logits: (B, num_classes)       — used with CrossEntropyLoss
        - embeddings: (B, embedding_dim) — used with TripletLoss
    """
    def __init__(self, backbone: nn.Module, feature_dim: int,
                 num_classes: int, embedding_dim: int):
        super().__init__()
        self.backbone = backbone
        self.embed_head = nn.Sequential(
            nn.Linear(feature_dim, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x):
        features   = self.backbone(x)           # (B, feature_dim)
        embeddings = self.embed_head(features)  # (B, embedding_dim)
        logits     = self.classifier(embeddings)# (B, num_classes)
        return logits, embeddings

    def get_params(self, stage: int):
        """
        Returns parameter groups for two-stage fine-tuning.
        Stage 1: only embed_head + classifier
        Stage 2: all parameters
        """
        if stage == 1:
            return list(self.embed_head.parameters()) + \
                   list(self.classifier.parameters())
        return list(self.parameters())


# ── ResNet-50 ─────────────────────────────────────────────────────────────────
def build_resnet50(num_classes: int, embedding_dim: int,
                   pretrained: bool = True) -> FlowersModel:
    """Standard ResNet-50 pretrained on ImageNet-1k."""
    weights = tv_models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    base = tv_models.resnet50(weights=weights)
    feature_dim = base.fc.in_features
    base.fc = nn.Identity()  # Remove classification head; we attach our own
    return FlowersModel(base, feature_dim, num_classes, embedding_dim)


# ── EfficientNetV2-M ──────────────────────────────────────────────────────────
def build_efficientnetv2_m(num_classes: int, embedding_dim: int,
                            pretrained: bool = True) -> FlowersModel:
    """EfficientNetV2-M from timm with ImageNet-21k pretrained weights."""
    base = timm.create_model(
        "tf_efficientnetv2_m",
        pretrained=pretrained,
        num_classes=0,          # Remove classifier; timm returns features
        global_pool="avg",
    )
    feature_dim = base.num_features
    return FlowersModel(base, feature_dim, num_classes, embedding_dim)


# ── ConvNeXt-Base with Dilated Convolutions (Novel Architecture) ──────────────
class DilatedConvNeXtBlock(nn.Module):
    """
    Drop-in replacement for a ConvNeXt depthwise conv block that uses
    dilated convolution (dilation=2) to expand the receptive field.
    Applied to Stage 3 of ConvNeXt-Base.
    """
    def __init__(self, dim: int, dilation: int = 2):
        super().__init__()
        # Dilated depthwise conv — padding = dilation to preserve spatial size
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=dilation * 3,
                                dilation=dilation, groups=dim)
        self.norm  = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act     = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma   = nn.Parameter(torch.ones(dim) * 1e-6)

    def forward(self, x):
        residual = x
        x = self.dwconv(x)                         # (B, C, H, W)
        x = x.permute(0, 2, 3, 1)                  # (B, H, W, C) for LayerNorm
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = self.gamma * x
        x = x.permute(0, 3, 1, 2)                  # Back to (B, C, H, W)
        return residual + x


def _inject_dilated_blocks(convnext_model, stage_idx: int = 2,
                            dilation: int = 2):
    """
    Replaces ConvNeXt blocks in `stage_idx` with DilatedConvNeXtBlock.
    ConvNeXt stages are model.stages[0..3].
    """
    stage = convnext_model.stages[stage_idx]
    dim = stage.blocks[0].conv_dw.out_channels
    new_blocks = nn.Sequential(
        *[DilatedConvNeXtBlock(dim, dilation=dilation)
          for _ in range(len(stage.blocks))]
    )
    stage.blocks = new_blocks
    return convnext_model


def build_convnext_base_dilated(num_classes: int, embedding_dim: int,
                                 pretrained: bool = True) -> FlowersModel:
    """
    ConvNeXt-Base with dilated convolutions in Stage 3 (our novel modification).
    Dilation=2 expands the receptive field without adding parameters.
    """
    base = timm.create_model(
        "convnext_base",
        pretrained=pretrained,
        num_classes=0,
        global_pool="avg",
    )
    base = _inject_dilated_blocks(base, stage_idx=2, dilation=2)
    feature_dim = base.num_features
    return FlowersModel(base, feature_dim, num_classes, embedding_dim)


# ── Factory ───────────────────────────────────────────────────────────────────
BACKBONE_REGISTRY = {
    "resnet50":              build_resnet50,
    "efficientnetv2_m":      build_efficientnetv2_m,
    "convnext_base_dilated": build_convnext_base_dilated,
}


def build_model(cfg: dict) -> FlowersModel:
    """Instantiate model from config."""
    backbone_name  = cfg["model"]["backbone"]
    pretrained     = cfg["model"]["pretrained"]
    num_classes    = cfg["data"]["num_classes"]
    embedding_dim  = cfg["model"]["embedding_dim"]

    if backbone_name not in BACKBONE_REGISTRY:
        raise ValueError(f"Unknown backbone: {backbone_name}. "
                         f"Choose from {list(BACKBONE_REGISTRY.keys())}")

    print(f"[Model] Building {backbone_name} "
          f"(pretrained={pretrained}, embedding_dim={embedding_dim})")
    return BACKBONE_REGISTRY[backbone_name](num_classes, embedding_dim, pretrained)
