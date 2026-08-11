"""
model_corners_regress.py
-------------------------
Approach A (Section 5): CNN encoder + FC head -> 8 normalized corner coords.

v3 ARCHITECTURE CHANGE (this is the fix for "predictions are bad/offset"):

Your original head did:
    5 conv stages (384 -> 12x12 feature map) -> AdaptiveAvgPool2d(1) -> FC -> 8 coords

AdaptiveAvgPool2d(1) is Global Average Pooling: it collapses the ENTIRE
12x12x256 feature map into a single 256-length vector by averaging every
spatial location together. That's the right tool for "is a cat present
anywhere in this image" (classification), but it is actively wrong for
"where exactly is the top-left corner" (localization) -- it throws away
ALL spatial layout before the FC head ever sees it. The FC head is then
trying to reconstruct 4 (x,y) positions from a vector that no longer
encodes "left vs right" or "top vs bottom" in any spatially grounded way.
This is a very plausible reason your corner boxes look rotated/offset
rather than just "a bit noisy."

Fix: two changes together --
  1. One fewer downsampling stage (5 -> 4), so the final feature map is
     bigger (384 -> 24x24 instead of 12x12) -- less spatial info destroyed
     before pooling even starts.
  2. AdaptiveAvgPool2d(1) -> AdaptiveAvgPool2d(pool_size) with pool_size=6
     by default. This keeps a coarse 6x6 spatial grid (instead of 1 point)
     going into the FC head, so "which region of the image" survives into
     the coordinate prediction. Flatten (not GAP-to-1) before the FC layers.

This does change the parameter count and checkpoint shape vs. your old
model -- old checkpoints won't load into this class. That's expected;
retrain from scratch with train_corners.py --tag v3.

Dropout/regularization design is unchanged from the previous fix:
Dropout2d in the last two conv stages (not the first two, which handle
low-level edge features you don't want to damage), lighter FC dropout,
and AdamW weight_decay handles the rest (see train_corners.py).

v3.1 UPDATE: default dropout rates lowered (spatial 0.15->0.05, FC
0.2->0.1). On a 40-scan dataset with a fixed epoch budget, heavier
dropout doesn't fix overfitting that isn't happening (train and val
error tracked closely together in practice) -- it just adds noise that
slows convergence, so the dropout run ends up looking worse simply
because it ran out of epochs before catching up. Lighter dropout
converges closer to the no-dropout run's speed while still adding some
regularization. Both rates are now constructor args, also exposed as
--spatial-dropout-p / --fc-dropout-p in train_corners.py, so you can
tune them without editing this file.
"""
import torch
import torch.nn as nn


class ConvStage(nn.Module):
    """(Conv3x3 -> BN -> ReLU) x2, optional Dropout2d, then MaxPool."""

    def __init__(self, in_ch: int, out_ch: int, dropout_p: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout_p > 0:
            layers.append(nn.Dropout2d(dropout_p))
        layers.append(nn.MaxPool2d(2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CornerRegressor(nn.Module):
    """
    4 downsampling stages (384 -> 192 -> 96 -> 48 -> 24 at default input
    size), channels 3 -> 16 -> 32 -> 64 -> 128, then AdaptiveAvgPool to a
    6x6 grid (NOT a single vector) before the FC head, so spatial layout
    survives into the coordinate prediction.
    """

    def __init__(self, base_channels: int = 16, use_dropout: bool = False,
                 spatial_dropout_p: float = 0.05, fc_dropout_p: float = 0.1,
                 pool_size: int = 6):
        super().__init__()
        c = base_channels
        sp = spatial_dropout_p if use_dropout else 0.0

        self.stage1 = ConvStage(3, c)                       # /2  -- no dropout, low-level features
        self.stage2 = ConvStage(c, c * 2)                    # /4  -- no dropout
        self.stage3 = ConvStage(c * 2, c * 4, dropout_p=sp)  # /8
        self.stage4 = ConvStage(c * 4, c * 8, dropout_p=sp)  # /16 -- final map, e.g. 24x24 at 384 input

        self.pool = nn.AdaptiveAvgPool2d(pool_size)  # keeps a pool_size x pool_size spatial grid
        flat_dim = c * 8 * pool_size * pool_size

        head_layers = [nn.Linear(flat_dim, c * 8), nn.ReLU(inplace=True)]
        if use_dropout:
            head_layers.append(nn.Dropout(p=fc_dropout_p))
        head_layers += [nn.Linear(c * 8, 8), nn.Sigmoid()]
        self.head = nn.Sequential(*head_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x).flatten(1)
        return self.head(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    for use_dropout in (False, True):
        model = CornerRegressor(use_dropout=use_dropout)
        x = torch.rand(2, 3, 384, 384)
        out = model(x)
        assert out.shape == (2, 8)
        assert out.min() >= 0.0 and out.max() <= 1.0
        print(f"use_dropout={use_dropout}: {model.count_parameters():,} params, OK")