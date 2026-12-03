import torch
import torch.nn as nn

from model_enhance import DoubleConv, Down, Up


class CornerHeatmapUNet(nn.Module):
    """Same topology as EnhancementUNet, 4-channel heatmap output head, optional dropout."""

    def __init__(self, base_channels: int = 32, use_dropout: bool = False,
                 dropout_p: float = 0.2):
        super().__init__()
        c = base_channels
        self.in_conv = DoubleConv(3, c)
        self.down1 = Down(c, c * 2)
        self.down2 = Down(c * 2, c * 4)
        self.down3 = Down(c * 4, c * 8)
        self.bottleneck = Down(c * 8, c * 16)

        self.bottleneck_drop = nn.Dropout2d(dropout_p) if use_dropout else nn.Identity()

        self.up1 = Up(c * 16, c * 8, c * 8)
        self.up1_drop = nn.Dropout2d(dropout_p * 0.5) if use_dropout else nn.Identity()
        self.up2 = Up(c * 8, c * 4, c * 4)
        self.up3 = Up(c * 4, c * 2, c * 2)
        self.up4 = Up(c * 2, c, c)

        self.out_conv = nn.Conv2d(c, 4, kernel_size=1)
        self.out_act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.in_conv(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.bottleneck(x4)
        x5 = self.bottleneck_drop(x5)

        x = self.up1(x5, x4)
        x = self.up1_drop(x)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        return self.out_act(self.out_conv(x))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def make_gaussian_heatmaps(corners_norm: torch.Tensor, out_size: tuple[int, int],
                            sigma: float = 6.0) -> torch.Tensor:
    """Build (B, 4, H, W) target Gaussian heatmaps from (B, 8) normalized corners."""
    B = corners_norm.shape[0]
    H, W = out_size
    device = corners_norm.device
    pts = corners_norm.view(B, 4, 2)

    ys = torch.arange(H, device=device, dtype=torch.float32).view(1, 1, H, 1)
    xs = torch.arange(W, device=device, dtype=torch.float32).view(1, 1, 1, W)

    cx = (pts[..., 0] * (W - 1)).view(B, 4, 1, 1)
    cy = (pts[..., 1] * (H - 1)).view(B, 4, 1, 1)

    heatmaps = torch.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2))
    return heatmaps


def hard_argmax_corners(heatmaps: torch.Tensor) -> torch.Tensor:
    B, K, H, W = heatmaps.shape
    flat = heatmaps.view(B, K, -1)
    idx = flat.argmax(dim=-1)
    y = (idx // W).float() / (H - 1)
    x = (idx % W).float() / (W - 1)
    return torch.stack([x, y], dim=-1).view(B, K * 2)


def soft_argmax_corners(heatmaps: torch.Tensor, temperature: float = 10.0) -> torch.Tensor:
    B, K, H, W = heatmaps.shape
    device = heatmaps.device
    flat = heatmaps.view(B, K, -1)
    weights = torch.softmax(flat * temperature, dim=-1)

    ys = torch.arange(H, device=device, dtype=torch.float32).repeat_interleave(W)
    xs = torch.arange(W, device=device, dtype=torch.float32).repeat(H)

    x_coord = (weights * xs.view(1, 1, -1)).sum(-1) / (W - 1)
    y_coord = (weights * ys.view(1, 1, -1)).sum(-1) / (H - 1)
    return torch.stack([x_coord, y_coord], dim=-1).view(B, K * 2)


def coord_loss_weight_schedule(epoch: int, warmup_epochs: int = 3,
                                start_weight: float = 0.3, end_weight: float = 1.0) -> float:

    if epoch >= warmup_epochs:
        return end_weight
    frac = epoch / max(warmup_epochs, 1)
    return start_weight + (end_weight - start_weight) * frac


if __name__ == "__main__":
    for use_dropout in (False, True):
        model = CornerHeatmapUNet(base_channels=32, use_dropout=use_dropout)
        B, H, W = 2, 256, 256
        x = torch.rand(B, 3, H, W)
        out = model(x)
        assert out.shape == (B, 4, H, W)

        fake_corners = torch.rand(B, 8)
        targets = make_gaussian_heatmaps(fake_corners, (H, W))
        recovered_soft = soft_argmax_corners(targets)
        err_soft = (recovered_soft - fake_corners).abs().mean().item()
        print(f"use_dropout={use_dropout}: {model.count_parameters():,} params, "
              f"round-trip soft-argmax err={err_soft:.4f}")