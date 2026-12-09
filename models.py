import torch
from torch import nn
import torch.nn.functional as F
import torchvision
from torchvision.models.segmentation import deeplabv3_resnet50


class DoubleConv(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv = DoubleConv(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class ResNetUNet(nn.Module):
    CH = {
        "resnet18": [64, 64, 128, 256, 512],
        "resnet34": [64, 64, 128, 256, 512],
        "resnet50": [64, 256, 512, 1024, 2048],
    }

    def __init__(self, num_classes: int, backbone: str = "resnet34"):
        super().__init__()
        encoder = getattr(torchvision.models, backbone)(weights=None)
        channels = self.CH[backbone]
        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.pool = encoder.maxpool
        self.l1, self.l2, self.l3, self.l4 = (
            encoder.layer1,
            encoder.layer2,
            encoder.layer3,
            encoder.layer4,
        )
        self.u4 = UpBlock(channels[4], channels[3], 256)
        self.u3 = UpBlock(256, channels[2], 128)
        self.u2 = UpBlock(128, channels[1], 64)
        self.u1 = UpBlock(64, channels[0], 32)
        self.final = DoubleConv(32, 32)
        self.head = nn.Conv2d(32, num_classes, 1)
        self.cls = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(channels[4], num_classes),
        )

    def forward(self, x: torch.Tensor):
        x0 = self.stem(x)
        x1 = self.l1(self.pool(x0))
        x2 = self.l2(x1)
        x3 = self.l3(x2)
        x4 = self.l4(x3)
        y = self.u1(self.u2(self.u3(self.u4(x4, x3), x2), x1), x0)
        y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.final(y)), self.cls(x4)


class DeepLab(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.net = deeplabv3_resnet50(
            weights=None,
            weights_backbone=None,
            num_classes=num_classes,
            aux_loss=False,
        )

    def forward(self, x: torch.Tensor):
        return self.net(x)["out"], None


def build_model(name: str, num_classes: int) -> nn.Module:
    if name.startswith("ResNet34-HR"):
        return ResNetUNet(num_classes=num_classes, backbone="resnet34")
    if name == "DeepLabV3-R50":
        return DeepLab(num_classes=num_classes)
    raise ValueError(f"Unsupported exported model: {name}")
