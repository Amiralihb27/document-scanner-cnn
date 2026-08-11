
import torch
import torch.nn as nn

class DoubleConv(nn.Module):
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
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))

class Up(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch // 2 + skip_ch, out_ch)
    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)

class EnhancementUNet(nn.Module):
# ADDED: `use_dropout=True` parameter
    def __init__(self, base_channels: int = 16, depth: int = 3, use_dropout: bool = True):
        super().__init__()
        assert depth >= 2, "need at least 2 levels for skip connections to make sense"
        self.depth = depth
        self.use_dropout = use_dropout
        c = base_channels

        channels = [c * (2 ** i) for i in range(depth + 1)]

        self.in_conv = DoubleConv(3, channels[0])
        self.downs = nn.ModuleList([
            Down(channels[i], channels[i + 1]) for i in range(depth)
        ])

        # ADDED: Dropout Layer (Section 6 Requirement)
        self.dropout = nn.Dropout2d(p=0.2)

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

        # ADDED: Apply dropout at the bottleneck
        if self.use_dropout:
            x = self.dropout(x)

        for i, up in enumerate(self.ups):
            skip = skips[-(i + 2)]
            x = up(x, skip)

        return self.out_act(self.out_conv(x))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)