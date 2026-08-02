"""
losses.py
---------
Implements the loss discussion in Section 3.2: plain MSE blurs text, so we
combine L1 (pixel accuracy) + SSIM (structural/perceptual similarity) +
a gradient loss (L1 between Sobel edge maps, since "text legibility lives
in the edges").

Everything here is implemented from scratch with torch conv2d -- no
pretrained perceptual-loss networks, consistent with the "no pretrained
weights" rule that governs the rest of the project.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------
# SSIM (Structural Similarity), implemented per the formula in the PDF:
#   SSIM(x,y) = (2*mu_x*mu_y + c1)(2*sigma_xy + c2) /
#               (mu_x^2 + mu_y^2 + c1)(sigma_x^2 + sigma_y^2 + c2)
# computed over local Gaussian-weighted windows, then averaged.
# --------------------------------------------------------------------------

def _gaussian_window(window_size: int, sigma: float, channels: int, device, dtype) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=dtype, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).unsqueeze(1)
    window_2d = g @ g.t()  # (window_size, window_size)
    window = window_2d.expand(channels, 1, window_size, window_size).contiguous()
    return window


def ssim(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11,
         data_range: float = 1.0) -> torch.Tensor:
    """
    img1, img2: (B, C, H, W), values expected in [0, data_range].
    Returns a scalar SSIM averaged over the batch (1.0 = identical).
    """
    channels = img1.shape[1]
    window = _gaussian_window(window_size, sigma=1.5, channels=channels,
                               device=img1.device, dtype=img1.dtype)
    pad = window_size // 2

    mu1 = F.conv2d(img1, window, padding=pad, groups=channels)
    mu2 = F.conv2d(img2, window, padding=pad, groups=channels)

    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=pad, groups=channels) - mu1_mu2

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    numerator = (2 * mu1_mu2 + c1) * (2 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = numerator / denominator

    return ssim_map.mean()


class SSIMLoss(nn.Module):
    """1 - SSIM, so minimizing this loss maximizes structural similarity."""

    def __init__(self, window_size: int = 11, data_range: float = 1.0):
        super().__init__()
        self.window_size = window_size
        self.data_range = data_range

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return 1.0 - ssim(pred, target, self.window_size, self.data_range)


# --------------------------------------------------------------------------
# Gradient / Sobel edge loss: "text legibility lives in the edges"
# --------------------------------------------------------------------------

class GradientLoss(nn.Module):
    """L1 distance between Sobel-gradient magnitudes of pred vs target."""

    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = sobel_x.t()
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

    def _sobel_mag(self, img: torch.Tensor) -> torch.Tensor:
        # Apply per-channel (depthwise) Sobel, then combine channels back.
        c = img.shape[1]
        kx = self.sobel_x.to(img.dtype).repeat(c, 1, 1, 1)
        ky = self.sobel_y.to(img.dtype).repeat(c, 1, 1, 1)
        gx = F.conv2d(img, kx, padding=1, groups=c)
        gy = F.conv2d(img, ky, padding=1, groups=c)
        return torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(self._sobel_mag(pred), self._sobel_mag(target))


# --------------------------------------------------------------------------
# Combined loss used for training the enhancement network
# --------------------------------------------------------------------------

class EnhancementLoss(nn.Module):
    """
    total = l1_weight * L1 + ssim_weight * (1 - SSIM) + grad_weight * GradientL1

    Defaults are a reasonable starting point per the image-restoration
    literature the hint points to; treat them as hyperparameters to tune
    once you see training curves.
    """

    def __init__(self, l1_weight: float = 1.0, ssim_weight: float = 1.0,
                 grad_weight: float = 0.5):
        super().__init__()
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
        self.grad_weight = grad_weight
        self.ssim_loss = SSIMLoss()
        self.grad_loss = GradientLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        l1 = F.l1_loss(pred, target)
        s = self.ssim_loss(pred, target)
        g = self.grad_loss(pred, target)
        total = self.l1_weight * l1 + self.ssim_weight * s + self.grad_weight * g
        # Return components too, so train_enhance.py can log them separately
        return total, {"l1": l1.item(), "ssim_loss": s.item(), "grad_loss": g.item()}
