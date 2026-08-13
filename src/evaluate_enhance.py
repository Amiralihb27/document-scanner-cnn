"""
evaluate_enhance.py
--------------------
Section 3.3: PSNR/SSIM on all three synthetic buckets (train/val/test) in a
single table, plus the "do-nothing" baseline (metrics of the degraded input
itself, before any enhancement, measured on the test bucket).

Model architecture (base_channels, depth, rectified_size) is read from the
checkpoint's saved "args" metadata whenever available, so this never
silently mismatches train_enhance.py's configuration -- falls back to
CLI-provided values with a warning if an older checkpoint lacks that metadata.
"""
import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import build_datasets, build_frozen_eval_dataset, build_preloaded_datasets
from model_enhance import EnhancementUNet
from losses import ssim


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="../models/enhance_best_nodropout.pt")
    p.add_argument("--pool-dir", default=None, help="Path to pre-generated pool if using it")
    p.add_argument("--scans-dir", default="../data/scans")
    p.add_argument("--backgrounds-dir", default="../data/backgrounds")
    # Fallback only -- used if the checkpoint has no saved "args" metadata.
    p.add_argument("--rectified-size", type=int, default=256)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--train-eval-size", type=int, default=100,
                    help="How many frozen samples to draw from the TRAIN scans "
                         "for the Training row (there's no fixed train set otherwise)")
    p.add_argument("--device", default=None)
    return p.parse_args()


def calculate_psnr(img1: torch.Tensor, img2: torch.Tensor) -> float:
    mse = torch.mean((img1 - img2) ** 2).item()
    if mse == 0:
        return float("inf")
    return 20 * np.log10(1.0 / np.sqrt(mse))


def score_loader(loader, model, device, with_model: bool):
    """Returns (baseline_psnr, baseline_ssim, model_psnr, model_ssim) averaged over a loader."""
    b_psnrs, b_ssims, m_psnrs, m_ssims = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            x = batch["enhance_input"].to(device)
            y = batch["enhance_target"].to(device)

            b_psnrs.append(calculate_psnr(x, y))
            b_ssims.append(ssim(x, y).item())

            if with_model:
                pred = model(x)
                m_psnrs.append(calculate_psnr(pred, y))
                m_ssims.append(ssim(pred, y).item())

    baseline = (float(np.mean(b_psnrs)), float(np.mean(b_ssims)))
    model_scores = (float(np.mean(m_psnrs)), float(np.mean(m_ssims))) if with_model else (None, None)
    return baseline, model_scores


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # --- Load checkpoint and self-configure the architecture -----------------
    checkpoint = torch.load(args.model_path, map_location=device)
    ckpt_args = checkpoint.get("args")
    if ckpt_args:
        base_channels = ckpt_args.get("base_channels", args.base_channels)
        depth = ckpt_args.get("depth", args.depth)
        rect = ckpt_args.get("rectified_size", args.rectified_size)
        print(f"Using architecture from checkpoint metadata: base_channels={base_channels}, "
              f"depth={depth}, rectified_size={rect}")
    else:
        base_channels, depth, rect = args.base_channels, args.depth, args.rectified_size
        print("WARNING: checkpoint has no saved 'args' metadata (trained with an older "
              f"train_enhance.py?). Falling back to CLI values: base_channels={base_channels}, "
              f"depth={depth}, rectified_size={rect}. If load_state_dict fails below, these "
              "don't match what the checkpoint was actually trained with.")
    rectified_size = (rect, rect)

    model = EnhancementUNet(base_channels=base_channels, depth=depth).to(device)
    state = checkpoint["model_state"] if "model_state" in checkpoint else checkpoint
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded checkpoint (epoch {checkpoint.get('epoch', '?')}, "
          f"val_loss {checkpoint.get('val_loss', '?')})")

    # --- Build all three buckets ---------------------------------------------
    if args.pool_dir:
        train_ds, val_ds, test_ds = build_preloaded_datasets(args.pool_dir)
        train_eval_ds = train_ds  # pre-generated train pool is already fixed/frozen
    else:
        train_ds, val_ds, test_ds = build_datasets(
            args.scans_dir, args.backgrounds_dir, rectified_size=rectified_size,
            samples_per_epoch=10, val_test_size=100,  # samples_per_epoch unused for eval here
        )
        # Train has no fixed set by design -- build a frozen eval subset from
        # the SAME scans train saw, so we get a genuine "fit" number.
        train_eval_ds = build_frozen_eval_dataset(
            train_ds.scan_paths, train_ds.background_paths,
            rectified_size=rectified_size, size=args.train_eval_size,
        )

    results = {}
    for name, ds in [("Training", train_eval_ds), ("Validation", val_ds), ("Test", test_ds)]:
        loader = DataLoader(ds, batch_size=1, shuffle=False)
        baseline, model_scores = score_loader(loader, model, device, with_model=True)
        results[name] = {"baseline": baseline, "model": model_scores}
        print(f"  scored {name}...")

    # --- Print the Section 3.3 table -----------------------------------------
    print("\n" + "=" * 60)
    print("  PSNR / SSIM  (Section 3.3)")
    print("=" * 60)
    base_psnr, base_ssim = results["Test"]["baseline"]
    print(f"{'Do-nothing baseline (test)':<28} PSNR = {base_psnr:6.2f} dB | SSIM = {base_ssim:.4f}")
    print("-" * 60)
    for split in ("Training", "Validation", "Test"):
        p, s = results[split]["model"]
        print(f"{split:<28} PSNR = {p:6.2f} dB | SSIM = {s:.4f}")
    print("=" * 60)

    if results["Test"]["model"][0] <= base_psnr:
        print("WARNING: model's test PSNR does not beat the do-nothing baseline -- "
              "it isn't earning its parameters yet (see Section 3.3's note on this).")


if __name__ == "__main__":
    main()
