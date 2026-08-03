"""
Run this AFTER `pip install -r requirements.txt` in your venv (needs torch).
Checks:
  - forward pass produces the right output shape
  - output is in [0,1] (Sigmoid worked)
  - the combined loss computes and backpropagates (gradients reach the input)
  - parameter count, so you know roughly how big this model is
"""
import torch

from model_enhance import EnhancementUNet
from losses import EnhancementLoss, ssim


def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    model = EnhancementUNet(base_channels=32).to(device)
    print(f"Parameter count: {model.count_parameters():,}")

    # Use a size divisible by 16, matching dataset.py's rectified_size
    B, C, H, W = 2, 3, 256, 256
    x = torch.rand(B, C, H, W, device=device, requires_grad=True)
    target = torch.rand(B, C, H, W, device=device)

    out = model(x)
    print("Output shape:", tuple(out.shape))
    assert out.shape == (B, C, H, W), "Output shape mismatch!"
    assert out.min() >= 0.0 and out.max() <= 1.0, "Output not in [0,1] -- Sigmoid issue?"
    print("OK: output shape and range correct")

    loss_fn = EnhancementLoss().to(device)
    loss, components = loss_fn(out, target)
    print("Loss:", loss.item(), "components:", components)
    assert torch.isfinite(loss), "Loss is not finite!"

    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all(), "Gradients did not flow!"
    print("OK: loss computed and gradients flowed back to the input")

    # Sanity check SSIM itself: identical images -> SSIM should be ~1.0
    identical_ssim = ssim(target, target).item()
    print(f"SSIM(target, target) = {identical_ssim:.4f} (should be ~1.0)")
    assert identical_ssim > 0.99

    print("\nAll model/loss smoke tests passed.")


if __name__ == "__main__":
    main()
