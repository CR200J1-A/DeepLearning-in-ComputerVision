"""训练混合普通卷积和深度可分离卷积的 DS-CNN v2。"""

from torch import nn

from train_cnn import BasicCNN
from train_dscnn import DepthwiseSeparableConv, main


class DepthwiseSeparableCNNV2(BasicCNN):
    @staticmethod
    def conv_block(in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            DepthwiseSeparableConv(out_channels, out_channels),
            nn.MaxPool2d(2, 2),
        )


if __name__ == "__main__":
    main(model_factory=DepthwiseSeparableCNNV2, run_prefix="DSCNN_V2", description=__doc__)
