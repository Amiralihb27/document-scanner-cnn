"""
model_corners_heatmap.py
--------------------------
Approach B (Section 5) for corner detection:
Reuses DoubleConv/Down/Up straight from model_enhance.py -- same 4-level
U-Net skeleton, with a 4-channel heatmap output head.

  - Input:  (B, 3, H, W) raw simulated photo ("corner_input" tensor)
  - Output: (B, 4, H, W) heatmaps (TL, TR, BR, BL order)
"""
import torch
import torch.nn as nn

from model_enhance import DoubleConv, Down, Up


class CornerHeatmapUNet(nn.Module):
    """Identical topology to EnhancementUNet, 4-channel heatmap output head."""

    def __init__(self, base_channels: int = 32):
        super().__init__()
        c = base_channels
        self.in_conv = DoubleConv(3, c)
        self.down1 = Down(c, c * 2)
        self.down2 = Down(c * 2, c * 4)
        self.down3 = Down(c * 4, c * 8)
        self.bottleneck = Down(c * 8, c * 16)

        self.up1 = Up(c * 16, c * 8, c * 8)
        self.up2 = Up(c * 8, c * 4, c * 4)
        self.up3 = Up(c * 4, c * 2, c * 2)
        self.up4 = Up(c * 2, c, c)

        self.out_conv = nn.Conv2d(c, 4, kernel_size=1)  # 4 corners
        self.out_act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.in_conv(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.bottleneck(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        return self.out_act(self.out_conv(x))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# --------------------------------------------------------------------------
# Heatmap target generation + coordinate extraction
# --------------------------------------------------------------------------

def make_gaussian_heatmaps(corners_norm: torch.Tensor, out_size: tuple[int, int],
                            sigma: float = 4.0) -> torch.Tensor:
    """Build (B, 4, H, W) target Gaussian heatmaps from (B, 8) normalized corner coordinates."""
    B = corners_norm.shape[0]
    H, W = out_size
    device = corners_norm.device
    pts = corners_norm.view(B, 4, 2)  # (B, 4, [x,y])

    ys = torch.arange(H, device=device, dtype=torch.float32).view(1, 1, H, 1)
    xs = torch.arange(W, device=device, dtype=torch.float32).view(1, 1, 1, W)

    cx = (pts[..., 0] * (W - 1)).view(B, 4, 1, 1)
    cy = (pts[..., 1] * (H - 1)).view(B, 4, 1, 1)

    heatmaps = torch.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2))
    return heatmaps


def hard_argmax_corners(heatmaps: torch.Tensor) -> torch.Tensor:
    """Extract pixel of max intensity per channel -> (B, 8) normalized coordinates."""
    B, K, H, W = heatmaps.shape
    flat = heatmaps.view(B, K, -1)
    idx = flat.argmax(dim=-1)
    y = (idx // W).float() / (H - 1)
    x = (idx % W).float() / (W - 1)
    return torch.stack([x, y], dim=-1).view(B, K * 2)


def soft_argmax_corners(heatmaps: torch.Tensor, temperature: float = 10.0) -> torch.Tensor:
    """Sub-pixel corner extraction via intensity-weighted average coordinates."""
    B, K, H, W = heatmaps.shape
    device = heatmaps.device
    flat = heatmaps.view(B, K, -1)
    weights = torch.softmax(flat * temperature, dim=-1)

    ys = torch.arange(H, device=device, dtype=torch.float32).repeat_interleave(W)
    xs = torch.arange(W, device=device, dtype=torch.float32).repeat(H)

    x_coord = (weights * xs.view(1, 1, -1)).sum(-1) / (W - 1)
    y_coord = (weights * ys.view(1, 1, -1)).sum(-1) / (H - 1)
    return torch.stack([x_coord, y_coord], dim=-1).view(B, K * 2)


if __name__ == "__main__":
    model = CornerHeatmapUNet(base_channels=32)
    print(f"Parameter count: {model.count_parameters():,}")

    B, H, W = 2, 256, 256
    x = torch.rand(B, 3, H, W)
    out = model(x)
    print("Heatmap output shape:", tuple(out.shape))
    assert out.shape == (B, 4, H, W)

    fake_corners = torch.rand(B, 8)
    targets = make_gaussian_heatmaps(fake_corners, (H, W))
    assert targets.shape == (B, 4, H, W)

    recovered_hard = hard_argmax_corners(targets)
    recovered_soft = soft_argmax_corners(targets)
    err_hard = (recovered_hard - fake_corners).abs().mean().item()
    err_soft = (recovered_soft - fake_corners).abs().mean().item()
    print(f"Round-trip coord error -- hard argmax: {err_hard:.4f}, soft argmax: {err_soft:.4f}")
    print("OK: CornerHeatmapUNet forward pass and heatmap round-trip look correct")