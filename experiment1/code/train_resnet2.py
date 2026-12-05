"""训练与评估改进版小型残差网络（SmallResNetV2，ResNet-D AvgPool 捷径 + 双块阶段）。"""

from torch import nn

import train_cnn


class ResidualBlockV2(nn.Module):
    """采用 AvgPool + 1×1 投影捷径（ResNet-D 风格）的残差块。"""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            shortcut_layers = []
            if stride != 1:
                shortcut_layers.append(nn.AvgPool2d(kernel_size=2, stride=stride, ceil_mode=True))
            shortcut_layers.extend([
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_channels),
            ])
            self.shortcut = nn.Sequential(*shortcut_layers)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class SmallResNetV2(nn.Module):
    """改进版小型残差网络：每阶段 2 个残差块（下采样块 + 精炼块）+ AvgPool 捷径。"""

    def __init__(self, num_classes=20, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.features = nn.Sequential(
            nn.Sequential(ResidualBlockV2(32, 32, stride=2), ResidualBlockV2(32, 32, stride=1)),
            nn.Sequential(ResidualBlockV2(32, 64, stride=2), ResidualBlockV2(64, 64, stride=1)),
            nn.Sequential(ResidualBlockV2(64, 128, stride=2), ResidualBlockV2(128, 128, stride=1)),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        return self.classifier(x)


def main():
    train_cnn.BasicCNN = SmallResNetV2
    train_cnn.RUN_PREFIX = "RESNET_V2_"
    train_cnn.main()


if __name__ == "__main__":
    main()
