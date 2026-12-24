"""Frozen ImageNet ResNet50 with its original global average pooling."""
import torch
from torch import nn
from torchvision.models import resnet50, ResNet50_Weights

class ResNetEncoder(nn.Module):
    def __init__(self, weights="IMAGENET1K_V2"):
        super().__init__()
        self.weights = ResNet50_Weights[weights]
        self.backbone = resnet50(weights=self.weights)
        self.backbone.fc = nn.Identity()
        self.backbone.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        super().train(False)
        return self

    @torch.inference_mode()
    def forward(self, images):
        return self.backbone(images)
