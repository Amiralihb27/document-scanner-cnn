import argparse
import os
import time
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt

from dataset import build_datasets, build_preloaded_datasets # <-- Added import
from model_enhance import EnhancementUNet
from losses import EnhancementLoss

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scans-dir", default="../data/scans")
    p.add_argument("--backgrounds-dir", default="../data/backgrounds")
    p.add_argument("--out-dir", default="../outputs")
    
    # --- NEW ARGUMENT: Where to find the fast dataset ---
    p.add_argument("--pool-dir", default=None, help="If set, uses the ultra-fast pre-generated dataset.")
    
    p.add_argument("--rectified-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--samples-per-epoch", type=int, default=1000)
    p.add_argument("--val-test-size", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--depth", type=int, default=3,
                    help="Number of down/up levels in the U-Net (see model_enhance.py). "
                         "Must match whatever you pass to evaluate_enhance.py/infer_enhance.py "
                         "-- or better, just rely on the checkpoint's saved metadata (default).")
    p.add_argument("--num-workers", type=int, default=2) # Default changed to 2
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--patience", type=int, default=8,
                    help="Stop early if val_loss hasn't improved for this many epochs "
                         "in a row. Your own run showed val loss plateauing around "
                         "epoch 8-10, so training further just risks overfitting.")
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

    # --- USE THE FAST DATASET IF AVAILABLE ---
    if args.pool_dir:
        train_ds, val_ds, test_ds = build_preloaded_datasets(args.pool_dir)
    else:
        print("WARNING: Using live CPU generation. This will be very slow.")
        train_ds, val_ds, test_ds = build_datasets(
            args.scans_dir, args.backgrounds_dir,
            rectified_size=(args.rectified_size, args.rectified_size),
            samples_per_epoch=args.samples_per_epoch,
            val_test_size=args.val_test_size,
            split_seed=args.seed,
        )

    # --- OPTIMIZED DATALOADER ---
    # pin_memory=True speeds up transfer to GPU. prefetch_factor prepares next batches in advance.
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, drop_last=True, 
                               pin_memory=True, prefetch_factor=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    model = EnhancementUNet(base_channels=args.base_channels, depth=args.depth).to(device)
    loss_fn = EnhancementLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    epochs_since_improvement = 0
    ckpt_path = os.path.join(args.out_dir, "enhance_best.pt")

    print(f"\nStarting training: {args.epochs} epochs, batch size {args.batch_size}, "
          f"early-stopping patience={args.patience}")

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
              f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | {dt:.1f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_since_improvement = 0
            torch.save({
                "model_state": model.state_dict(),
                "epoch": epoch,
                "val_loss": val_loss,
                # Saved so evaluate_enhance.py / infer_enhance.py can rebuild the
                # EXACT same architecture automatically -- critical now that
                # base_channels/depth/rectified_size are all configurable.
                "args": vars(args),
            }, ckpt_path)
        else:
            epochs_since_improvement += 1
            if epochs_since_improvement >= args.patience:
                print(f"\nEarly stopping: val_loss hasn't improved for {args.patience} "
                      f"epochs (best was {best_val_loss:.4f}). Stopping at epoch {epoch}/{args.epochs}.")
                break

    plt.figure(figsize=(7, 5))
    plt.plot(history["train_loss"], label="train")
    plt.plot(history["val_loss"], label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(os.path.join(args.out_dir, "enhance_loss_curve.png"))

if __name__ == "__main__":
    main()