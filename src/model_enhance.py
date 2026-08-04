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

    H and W should be divisible by 2**depth (e.g. depth=3 -> divisible by 8;
    depth=4 -> divisible by 16).

    `depth` and `base_channels` control model size/complexity directly:
        depth=4, base_channels=32  -> ~7.8M params (the original default)
        depth=3, base_channels=16  -> ~0.5M params (a much lighter, still
                                       fully valid encoder-decoder-with-skips
                                       architecture -- a reasonable choice
                                       given only ~40 training scans)
    Fewer/smaller layers won't fix a CPU-bound data-generation bottleneck,
    but they do mean less GPU memory, faster steps, and a simpler model to
    explain and defend, which matters for a course project.
    """

    def __init__(self, base_channels: int = 16, depth: int = 3):
        super().__init__()
        assert depth >= 2, "need at least 2 levels for skip connections to make sense"
        self.depth = depth
        c = base_channels

        channels = [c * (2 ** i) for i in range(depth + 1)]  # e.g. depth=3 -> [16,32,64,128]

        self.in_conv = DoubleConv(3, channels[0])
        self.downs = nn.ModuleList([
            Down(channels[i], channels[i + 1]) for i in range(depth)
        ])
        self.ups = nn.ModuleList([
            Up(channels[i + 1], channels[i], channels[i]) for i in reversed(range(depth))
        ])

        self.out_conv = nn.Conv2d(channels[0], 3, kernel_size=1)
        self.out_act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = [self.in_conv(x)]
        for down in self.downs:
            skips.append(down(skips[-1]))

        x = skips[-1]
        for i, up in enumerate(self.ups):
            skip = skips[-(i + 2)]
            x = up(x, skip)

        return self.out_act(self.out_conv(x))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
