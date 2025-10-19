from __future__ import annotations
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    in_feats = model.fc.in_features
    model.fc = nn.Linear(in_feats, num_classes)
    return model
