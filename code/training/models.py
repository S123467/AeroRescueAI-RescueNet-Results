from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AttentionGate(nn.Module):
    def __init__(self, gate_channels: int, skip_channels: int, inner_channels: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(gate_channels, inner_channels, 1, bias=False),
            nn.BatchNorm2d(inner_channels),
        )
        self.skip = nn.Sequential(
            nn.Conv2d(skip_channels, inner_channels, 1, bias=False),
            nn.BatchNorm2d(inner_channels),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inner_channels, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        weights = self.psi(F.relu(self.gate(gate) + self.skip(skip), inplace=True))
        return skip * weights


class UNet(nn.Module):
    def __init__(self, num_classes: int = 11, base_channels: int = 32, attention: bool = False) -> None:
        super().__init__()
        c = base_channels
        self.attention = attention
        self.enc1 = ConvBlock(3, c)
        self.enc2 = ConvBlock(c, c * 2)
        self.enc3 = ConvBlock(c * 2, c * 4)
        self.enc4 = ConvBlock(c * 4, c * 8)
        self.center = ConvBlock(c * 8, c * 16)

        self.up4 = nn.ConvTranspose2d(c * 16, c * 8, 2, stride=2)
        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, 2, stride=2)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 2, stride=2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 2, stride=2)

        if attention:
            self.att4 = AttentionGate(c * 8, c * 8, c * 4)
            self.att3 = AttentionGate(c * 4, c * 4, c * 2)
            self.att2 = AttentionGate(c * 2, c * 2, c)
            self.att1 = AttentionGate(c, c, max(c // 2, 1))

        self.dec4 = ConvBlock(c * 16, c * 8)
        self.dec3 = ConvBlock(c * 8, c * 4)
        self.dec2 = ConvBlock(c * 4, c * 2)
        self.dec1 = ConvBlock(c * 2, c)
        self.out = nn.Conv2d(c, num_classes, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        center = self.center(self.pool(e4))

        d4 = self.up4(center)
        s4 = self.att4(d4, e4) if self.attention else e4
        d4 = self.dec4(torch.cat([s4, d4], dim=1))

        d3 = self.up3(d4)
        s3 = self.att3(d3, e3) if self.attention else e3
        d3 = self.dec3(torch.cat([s3, d3], dim=1))

        d2 = self.up2(d3)
        s2 = self.att2(d2, e2) if self.attention else e2
        d2 = self.dec2(torch.cat([s2, d2], dim=1))

        d1 = self.up1(d2)
        s1 = self.att1(d1, e1) if self.attention else e1
        d1 = self.dec1(torch.cat([s1, d1], dim=1))
        return self.out(d1)


def create_model(name: str, num_classes: int = 11, base_channels: int = 32) -> nn.Module:
    normalized = name.lower().replace("_", "-")
    if normalized in {"lightweight-unet", "unet"}:
        return UNet(num_classes=num_classes, base_channels=base_channels, attention=False)
    if normalized in {"attention-unet", "attunet", "aunet"}:
        return UNet(num_classes=num_classes, base_channels=base_channels, attention=True)
    raise ValueError(f"unknown model: {name}")
