"""
model_corners_regress.py
-------------------------
Approach A (Section 5) for corner detection: a CNN encoder + fully-connected
head that directly regresses the 8 normalized corner coordinates.

Matches dataset.py's existing corner labels exactly, no new label format:
  - Input:  "corner_input" -- (B, 3, H, W), raw simulated photo, values in
            [0,1]. H, W should match corner_input_size (384x384 by default).
  - Output: (B, 8), same flattening as "corners_norm" -- reshape(-1) of a
            (4,2) array in TL, TR, BR, BL order, i.e.
            [x_TL, y_TL, x_TR, y_TR, x_BR, y_BR, x_BL, y_BL], each in [0,1].

No Dropout yet -- Section 6 adds it later, same staged approach
model_enhance.py used (BatchNorm now, Dropout in the regularization pass).
"""
import torch
import torch.nn as nn


class ConvStage(nn.Module):
    """(Conv3x3 -> BN -> ReLU) x2, then MaxPool -- one encoder stage."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CornerRegressor(nn.Module):
    """
    5 downsampling stages (384 -> 192 -> 96 -> 48 -> 24 -> 12 at the default
    input size), channels 3 -> 16 -> 32 -> 64 -> 128 -> 256, then global
    average pooling + a small FC head -> 8 coordinates.

    Global average pooling (rather than flattening the full spatial map)
    keeps the FC head small and makes the model agnostic to the exact
    corner_input_size -- resize that in dataset.py later without having to
    touch this architecture.
    """

    def __init__(self, base_channels: int = 16):
        super().__init__()
        c = base_channels
        self.stage1 = ConvStage(3, c)            # /2
        self.stage2 = ConvStage(c, c * 2)        # /4
        self.stage3 = ConvStage(c * 2, c * 4)    # /8
        self.stage4 = ConvStage(c * 4, c * 8)    # /16
        self.stage5 = ConvStage(c * 8, c * 16)   # /32

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(c * 16, c * 8),
            nn.ReLU(inplace=True),
            nn.Linear(c * 8, 8),
            nn.Sigmoid(),  # matches corners_norm's own [0,1] normalization
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.gap(x).flatten(1)
        return self.head(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick shape smoke test -- mirrors test_model.py's style for model_enhance.py
    model = CornerRegressor()
    print(f"Parameter count: {model.count_parameters():,}")
    x = torch.rand(2, 3, 384, 384)
    out = model(x)
    print("Output shape:", tuple(out.shape))
    assert out.shape == (2, 8)
    assert out.min() >= 0.0 and out.max() <= 1.0
    print("OK: CornerRegressor forward pass shape/range correct")