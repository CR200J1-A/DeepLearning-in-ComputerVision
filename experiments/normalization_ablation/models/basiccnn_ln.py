"""BasicCNN with explicit LayerNorm2d (identical conv/pool/activation/head to BasicCNNBN)."""
from torch import nn

from .layer_norm2d import LayerNorm2d


class ConvBlockLN(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            LayerNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            LayerNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

    def forward(self, x):
        return self.layers(x)


class BasicCNNLN(nn.Module):
    def __init__(self, num_classes: int = 20, dropout: float = 0.2):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlockLN(1, 32),
            ConvBlockLN(32, 64),
            ConvBlockLN(64, 128),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
