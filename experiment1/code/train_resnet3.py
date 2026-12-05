"""训练与评估空间金字塔池化版小型残差网络（SmallResNetPool2x2：将 1×1 GAP 改为 2×2 空间池化）。"""

from torch import nn

import train_cnn
from train_resnet import ResidualBlock


class SmallResNetPool2x2(nn.Module):
    """在 SmallResNet 基础上仅将末端全局池化改为 2×2 空间池化以保留象限位置信息。"""

    def __init__(self, num_classes=20, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.features = nn.Sequential(
            ResidualBlock(32, 32, stride=2),
            ResidualBlock(32, 64, stride=2),
            ResidualBlock(64, 128, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.AvgPool2d(kernel_size=4, stride=4),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128 * 4, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        return self.classifier(x)


def main():
    train_cnn.BasicCNN = SmallResNetPool2x2
    train_cnn.RUN_PREFIX = "RESNET_POOL2X2_"
    train_cnn.main()


if __name__ == "__main__":
    main()
