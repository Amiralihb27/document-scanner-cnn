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