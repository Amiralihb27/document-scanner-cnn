"""
model_enhance.py
-----------------
Implements Section 3.1: an original (not imported) encoder-decoder with
skip connections for the enhancement network. No pretrained weights, no
Dropout in this version (Dropout is added later in Section 6).

Architecture: 4-level U-Net-style network.
  Encoder:  3 -> 32 -> 64 -> 128 -> 256          (Conv+Conv+MaxPool each level)
  Bottleneck: 256 -> 512
  Decoder:  512 -> 256 -> 128 -> 64 -> 32         (Upsample+concat skip+Conv+Conv)
  Head:     32 -> 3, Sigmoid (output already normalized to [0,1], matching
            the dataset's normalization)

BatchNorm is used for training stability (it is NOT an explicit
regularizer like Dropout/weight-decay, so it doesn't conflict with the
"no dropout / no explicit regularization" rule for this first version).
"""
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """(Conv3x3 -> BN -> ReLU) x 2 -- the basic building block at every level."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    """MaxPool then DoubleConv -- one encoder step."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class Up(nn.Module):
    """Upsample, concat with the matching encoder skip connection, then DoubleConv."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Guard against off-by-one size mismatches from odd input dimensions
        if x.shape[-2:] != skip.shape[-2:]:
            x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear",
                                           align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class EnhancementUNet(nn.Module):
    """
    Input:  (B, 3, H, W) degraded rectified crop, values in [0,1]
    Output: (B, 3, H, W) enhanced/clean prediction, values in [0,1]

    H and W should be divisible by 16 (4 pooling levels) -- 512x512, 256x256,
    384x384 etc. all work; the dataset's rectified_size should be chosen
    accordingly.
    """

    def __init__(self, base_channels: int = 32):
        super().__init__()
        c = base_channels
        self.in_conv = DoubleConv(3, c)          # 512 -> 512, c
        self.down1 = Down(c, c * 2)              # 512 -> 256, 2c
        self.down2 = Down(c * 2, c * 4)          # 256 -> 128, 4c
        self.down3 = Down(c * 4, c * 8)          # 128 -> 64,  8c
        self.bottleneck = Down(c * 8, c * 16)    # 64  -> 32,  16c

        self.up1 = Up(c * 16, c * 8, c * 8)      # 32  -> 64
        self.up2 = Up(c * 8, c * 4, c * 4)       # 64  -> 128
        self.up3 = Up(c * 4, c * 2, c * 2)       # 128 -> 256
        self.up4 = Up(c * 2, c, c)               # 256 -> 512

        self.out_conv = nn.Conv2d(c, 3, kernel_size=1)
        self.out_act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.in_conv(x)        # skip 1 (full res)
        x2 = self.down1(x1)         # skip 2
        x3 = self.down2(x2)         # skip 3
        x4 = self.down3(x3)         # skip 4
        x5 = self.bottleneck(x4)    # bottleneck

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        return self.out_act(self.out_conv(x))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
