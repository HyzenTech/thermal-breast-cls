"""ResNet50 classifier (B1) and its 2,048 pooled features (B2)."""
from __future__ import annotations

import torch
import torch.nn as nn


def resnet50_classifier(num_classes: int, weights: str | None = "IMAGENET1K_V1") -> nn.Module:
    import torchvision.models as tvm
    m = tvm.resnet50(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def head_params(m: nn.Module):
    return list(m.fc.parameters())


def backbone_params(m: nn.Module):
    head = {id(p) for p in m.fc.parameters()}
    return [p for p in m.parameters() if id(p) not in head]


@torch.no_grad()
def pooled_features(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Global-average-pooled 2,048 features (everything except the final layer)."""
    fc, m.fc = m.fc, nn.Identity()
    try:
        return m(x)
    finally:
        m.fc = fc
