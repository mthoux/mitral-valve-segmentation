import torch
import torch.nn as nn

class SimpleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.filter1 = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1)
        self.norm1   = nn.BatchNorm2d(out_channels)
        self.act1    = nn.ReLU()

    def forward(self, x):
        x = self.filter1(x)
        x = self.norm1(x)
        x = self.act1(x)
        return x

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.filter1 = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1)
        self.norm1   = nn.BatchNorm2d(out_channels)
        self.act1    = nn.ReLU()

        self.filter2 = nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, padding=1)
        self.norm2   = nn.BatchNorm2d(out_channels)
        self.act2    = nn.ReLU()

    def forward(self, x):
        x = self.filter1(x)
        x = self.norm1(x)
        x = self.act1(x)

        x = self.filter2(x)
        x = self.norm2(x)
        x = self.act2(x)
        return x

class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.pool1 = nn.MaxPool2d(2)
        self.conv1 = DoubleConv(in_channels, out_channels)

    def forward(self, x):
        x = self.pool1(x)
        x = self.conv1(x)
        return x

class Up(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.up = nn.Upsample(scale_factor=2, mode="bilinear")
        self.conv1 = DoubleConv(in_channels+out_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        return x

class UNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.inc = DoubleConv(1, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)

        self.up1 = Up(256, 128)
        self.up2 = Up(128, 64)
        self.up3 = Up(64, 32)
        self.out = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        x5 = self.up1(x4, x3)
        x6 = self.up2(x5, x2)
        x7 = self.up3(x6, x1)
        x = self.out(x7)
        return x

if __name__ == "__main__":
    x = torch.randn(4, 1, 256, 256)
    model = UNet()
    print(model(x).shape)
    print(sum(p.numel() for p in model.parameters()))   # total number of learnable weights