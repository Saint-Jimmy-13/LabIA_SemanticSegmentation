"""Clean PyTorch implementation of a U-Net encoder-decoder for semantic segmentation."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Two consecutive 3x3 Conv -> BatchNorm -> ReLU layers."""

    def __init__(self, in_channels: int, out_channels: int, hidden_channels: int | None = None) -> None:
        super().__init__()
        mid = hidden_channels if hidden_channels is not None else out_channels
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, mid, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class EncoderStage(nn.Module):
    """Spatial downsampling (2x max-pool) followed by a ConvBlock."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv = ConvBlock(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class DecoderStage(nn.Module):
    """Spatial upsampling, skip-connection alignment/concatenation, and ConvBlock."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        upsample_mode: Literal["transpose", "bilinear"] = "transpose",
    ) -> None:
        super().__init__()
        if upsample_mode == "bilinear":
            self.upsample: nn.Module = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(in_channels, skip_channels, kernel_size=1, bias=False),
            )
        elif upsample_mode == "transpose":
            self.upsample = nn.ConvTranspose2d(
                in_channels, skip_channels, kernel_size=2, stride=2
            )
        else:
            raise ValueError(
                f"Unsupported upsample_mode={upsample_mode!r}; expected 'transpose' or 'bilinear'."
            )

        self.conv = ConvBlock(skip_channels * 2, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        # Pad if input spatial dimensions were odd
        diff_h = skip.shape[-2] - x.shape[-2]
        diff_w = skip.shape[-1] - x.shape[-1]
        if diff_h != 0 or diff_w != 0:
            x = F.pad(
                x,
                [
                    diff_w // 2,
                    diff_w - diff_w // 2,
                    diff_h // 2,
                    diff_h - diff_h // 2,
                ],
            )
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    """4-level U-Net for multi-spectral semantic segmentation.

    Args:
        in_channels: Number of input spectral bands (4 for BGRN Planet imagery).
        num_classes: Number of output segmentation classes (6 for DynamicEarthNet).
        base_channels: Feature channels in the first encoder stage (doubled at each level).
        upsample_mode: Either ``'transpose'`` (transposed convolution) or ``'bilinear'``.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 6,
        base_channels: int = 64,
        upsample_mode: Literal["transpose", "bilinear"] = "transpose",
    ) -> None:
        super().__init__()
        c = base_channels
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_channels = base_channels
        self.upsample_mode = upsample_mode

        # Encoder
        self.stem = ConvBlock(in_channels, c)
        self.enc1 = EncoderStage(c, c * 2)
        self.enc2 = EncoderStage(c * 2, c * 4)
        self.enc3 = EncoderStage(c * 4, c * 8)
        self.bottleneck = EncoderStage(c * 8, c * 16)

        # Decoder
        self.dec3 = DecoderStage(c * 16, c * 8, c * 8, upsample_mode=upsample_mode)
        self.dec2 = DecoderStage(c * 8, c * 4, c * 4, upsample_mode=upsample_mode)
        self.dec1 = DecoderStage(c * 4, c * 2, c * 2, upsample_mode=upsample_mode)
        self.dec0 = DecoderStage(c * 2, c, c, upsample_mode=upsample_mode)

        # Pixel-wise classification head
        self.head = nn.Conv2d(c, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem(x)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        b = self.bottleneck(s3)

        x = self.dec3(b, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)
        x = self.dec0(x, s0)
        return self.head(x)
