
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class VisualEncoder(nn.Module):
    """
    Pretrained ResNet18 visual encoder for SAR.

    Input:
        [B, 1, H, W]

    Output:
        [B, 256, H', W']

    Spatial output is approximately H/8 x W/8.
    """

    def __init__(
        self,
        out_channels: int = 256,
        pretrained: bool = True,
    ):
        super().__init__()

        weights = (
            ResNet18_Weights.DEFAULT
            if pretrained
            else None
        )

        backbone = resnet18(weights=weights)

        # Convert RGB first convolution to grayscale.
        old_conv = backbone.conv1

        new_conv = nn.Conv2d(
            in_channels=1,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )

        if pretrained:
            with torch.no_grad():
                new_conv.weight.copy_(
                    old_conv.weight.mean(dim=1, keepdim=True)
                )

        backbone.conv1 = new_conv

        # Keep spatial feature extraction.
        self.features = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
        )

        # ResNet18 layer2 outputs 128 channels.
        self.projection = nn.Sequential(
            nn.Conv2d(
                128,
                out_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.output_channels = out_channels

    def forward(self, images):
        features = self.features(images)
        features = self.projection(features)

        return features
