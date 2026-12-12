"""U-Net architecture for paired photo restoration."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two consecutive Conv-BN-ReLU blocks used throughout the U-Net."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """Initialize a DoubleConv block.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
        """
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the double convolution block.

        Args:
            x: Input feature map of shape ``[B, in_channels, H, W]``.

        Returns:
            Output feature map of shape ``[B, out_channels, H, W]``.
        """
        return self.block(x)


class DownBlock(nn.Module):
    """Encoder stage: MaxPool followed by DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """Initialize a downsampling block.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels after DoubleConv.
        """
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Downsample spatially and extract features.

        Args:
            x: Input feature map.

        Returns:
            Downsampled feature map with ``out_channels`` channels.
        """
        return self.conv(self.pool(x))


class UpBlock(nn.Module):
    """Decoder stage: bilinear upsample, channel projection, skip concat, DoubleConv."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        """Initialize an upsampling block.

        Args:
            in_channels: Channels coming from the previous decoder / bottleneck stage.
            skip_channels: Channels coming from the matching encoder skip connection.
            out_channels: Channels produced by the DoubleConv after concatenation.
        """
        super().__init__()
        self.up_conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.conv = DoubleConv(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Upsample ``x``, fuse with ``skip``, and refine features.

        Args:
            x: Feature map from the deeper decoder / bottleneck stage.
            skip: Matching encoder feature map for the skip connection.

        Returns:
            Upsampled and refined feature map.
        """
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.up_conv(x)

        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)

        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNetRestoration(nn.Module):
    """U-Net model for restoring damaged RGB photographs.

    The network maps a damaged image to a restored image of the same spatial
    size. Channel progression is controlled by ``base_channels`` (default 32):

    Encoder:  base → 2base → 4base → 8base
    Bottleneck: 8base → 16base
    Decoder:  16base → 8base → 4base → 2base → base
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 32,
    ) -> None:
        """Build the U-Net restoration network.

        Args:
            in_channels: Number of input image channels.
            out_channels: Number of output image channels.
            base_channels: Channel width of the first encoder level.
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        c5 = base_channels * 16

        # Encoder
        self.enc1 = DoubleConv(in_channels, c1)  # H×W
        self.enc2 = DownBlock(c1, c2)            # H/2
        self.enc3 = DownBlock(c2, c3)            # H/4
        self.enc4 = DownBlock(c3, c4)            # H/8

        # Bottleneck
        self.bottleneck = DownBlock(c4, c5)      # H/16

        # Decoder
        self.up1 = UpBlock(c5, c4, c4)           # → H/8
        self.up2 = UpBlock(c4, c3, c3)           # → H/4
        self.up3 = UpBlock(c3, c2, c2)           # → H/2
        self.up4 = UpBlock(c2, c1, c1)           # → H

        # Output projection to RGB in [0, 1]
        self.out_conv = nn.Conv2d(c1, out_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def _validate_input(self, x: torch.Tensor) -> None:
        """Validate input tensor rank, channels, and minimum spatial size."""
        if x.ndim != 4:
            raise ValueError(
                f"Expected a 4D input tensor [B, C, H, W], got shape {tuple(x.shape)} "
                f"with ndim={x.ndim}."
            )

        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {x.shape[1]} "
                f"(shape={tuple(x.shape)})."
            )

        height, width = x.shape[2], x.shape[3]
        if height < 16 or width < 16:
            raise ValueError(
                f"Input height and width must be at least 16, got H={height}, W={width}."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Restore a batch of damaged images.

        Args:
            x: Damaged images of shape ``[B, in_channels, H, W]``.

        Returns:
            Restored images of shape ``[B, out_channels, H, W]`` with values in ``[0, 1]``.
        """
        self._validate_input(x)

        # Encoder + skip features
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        # Bottleneck
        b = self.bottleneck(e4)

        # Decoder with skip connections
        d1 = self.up1(b, e4)
        d2 = self.up2(d1, e3)
        d3 = self.up3(d2, e2)
        d4 = self.up4(d3, e1)

        return self.sigmoid(self.out_conv(d4))


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Count total and trainable parameters of a model.

    Args:
        model: Any ``torch.nn.Module``.

    Returns:
        Tuple of ``(total_params, trainable_params)``.
    """
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return total, trainable
