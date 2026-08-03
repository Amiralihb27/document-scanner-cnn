"""
train_enhance.py
-----------------
Implements Section 3.2: train/val split, training loop, loss + optimizer +
hyperparameters, and a plot of train vs val loss per epoch. The synthetic
test bucket stays untouched here -- it's only used in evaluate_enhance.py
(Section 3.3).

Usage (from the src/ folder, with your venv active and torch installed):
    python train_enhance.py --epochs 30 --batch-size 8

Run with --help to see all options. Defaults are reasonable starting points
for a single local GPU or Colab T4; tune as needed.
"""
import argparse
import os
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")  # headless-safe (works over SSH / Colab / no display)
import matplotlib.pyplot as plt

from dataset import build_datasets
from model_enhance import EnhancementUNet
from losses import EnhancementLoss


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scans-dir", default="../data/scans")
    p.add_argument("--backgrounds-dir", default="../data/backgrounds")
    p.add_argument("--out-dir", default="../outputs")
    p.add_argument("--rectified-size", type=int, default=256,
                    help="Square size, must be divisible by 16 (e.g. 256, 384, 512)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--samples-per-epoch", type=int, default=1000,
                    help="Effective synthetic training-set size per epoch "
                         "(Section 3.2's 'Option': tune this to experiment with "
                         "many degradations of few scans vs few degradations of many scans)")
    p.add_argument("--val-test-size", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=0,
                    help="On Windows, keep this at 0 unless you wrap the launch "
                         "in `if __name__ == '__main__':` guards everywhere (already done here)")
    p.add_argument("--device", default=None, help="cuda / cpu / mps; auto-detects if unset")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def run_epoch(model, loader, loss_fn, optimizer, device, train: bool, desc: str = ""):
    model.train() if train else model.eval()
    total_loss, total_components, n_batches = 0.0, {"l1": 0.0, "ssim_loss": 0.0, "grad_loss": 0.0}, 0

    context = torch.enable_grad() if train else torch.no_grad()
    pbar = tqdm(loader, desc=desc, unit="batch", leave=False)
    with context:
        for batch in pbar:
            x = batch["enhance_input"].to(device)
            y = batch["enhance_target"].to(device)

            if train:
                optimizer.zero_grad()

            pred = model(x)
            loss, components = loss_fn(pred, y)

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            for k in total_components:
                total_components[k] += components[k]
            n_batches += 1
            pbar.set_postfix(avg_loss=f"{total_loss / n_batches:.4f}")

    avg_loss = total_loss / max(n_batches, 1)
    avg_components = {k: v / max(n_batches, 1) for k, v in total_components.items()}
    return avg_loss, avg_components


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    os.makedirs(args.out_dir, exist_ok=True)
    rect_size = (args.rectified_size, args.rectified_size)

    train_ds, val_ds, test_ds = build_datasets(
        args.scans_dir, args.backgrounds_dir,
        rectified_size=rect_size,
        samples_per_epoch=args.samples_per_epoch,
        val_test_size=args.val_test_size,
        split_seed=args.seed,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers)

    model = EnhancementUNet(base_channels=args.base_channels).to(device)
    print(f"Parameter count: {model.count_parameters():,}")

    loss_fn = EnhancementLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    ckpt_path = os.path.join(args.out_dir, "enhance_best.pt")

    print(f"\nStarting training: {args.epochs} epochs, {len(train_ds)} synthetic samples/epoch, "
          f"batch size {args.batch_size} ({len(train_ds) // args.batch_size} batches/epoch)\n")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_comp = run_epoch(model, train_loader, loss_fn, optimizer, device,
                                            train=True, desc=f"Epoch {epoch}/{args.epochs} [train]")
        val_loss, val_comp = run_epoch(model, val_loader, loss_fn, optimizer, device,
                                        train=False, desc=f"Epoch {epoch}/{args.epochs} [val]")
        dt = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(f"[{epoch:03d}/{args.epochs}] "
              f"train_loss={train_loss:.4f} (l1={train_comp['l1']:.4f} "
              f"ssim={train_comp['ssim_loss']:.4f} grad={train_comp['grad_loss']:.4f}) | "
              f"val_loss={val_loss:.4f} (l1={val_comp['l1']:.4f} "
              f"ssim={val_comp['ssim_loss']:.4f} grad={val_comp['grad_loss']:.4f}) | "
              f"{dt:.1f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({"model_state": model.state_dict(), "epoch": epoch,
                        "val_loss": val_loss, "args": vars(args)}, ckpt_path)
            print(f"  -> new best val_loss, saved checkpoint to {ckpt_path}")

    # Section 3.2: plot train vs val loss per epoch
    plt.figure(figsize=(7, 5))
    plt.plot(history["train_loss"], label="train")
    plt.plot(history["val_loss"], label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Combined loss (L1 + SSIM + gradient)")
    plt.title("Enhancement network training curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plot_path = os.path.join(args.out_dir, "enhance_loss_curve.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    print("Saved loss curve to", os.path.abspath(plot_path))
    print("Best checkpoint:", os.path.abspath(ckpt_path), f"(val_loss={best_val_loss:.4f})")


if __name__ == "__main__":
    main()
