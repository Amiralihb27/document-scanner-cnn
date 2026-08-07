import argparse, os, time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import build_datasets
from model_corners_regress import CornerRegressor
from model_corners_heatmap import CornerHeatmapUNet, make_gaussian_heatmaps, hard_argmax_corners, soft_argmax_corners

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--approach", choices=["A", "B"], required=True)
    p.add_argument("--scans-dir", default="../data/scans")
    p.add_argument("--backgrounds-dir", default="../data/backgrounds")
    p.add_argument("--out-dir", default="../outputs")
    p.add_argument("--corner-input-size", type=int, default=384)
    p.add_argument("--rectified-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--samples-per-epoch", type=int, default=1000)
    p.add_argument("--val-test-size", type=int, default=150)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--base-channels", type=int, default=16)
    p.add_argument("--loss", choices=["l1", "l2", "smooth_l1"], default="l1")
    p.add_argument("--heatmap-sigma", type=float, default=4.0)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()

def corner_pixel_error(pred_norm, target_norm, ref_size):
    diff = (pred_norm - target_norm).view(-1, 4, 2) * ref_size
    return torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8).mean().item()

def run_epoch(model, loader, optimizer, device, args, train: bool, desc: str = ""):
    model.train() if train else model.eval()
    loss_l1 = nn.L1Loss()
    loss_mse = nn.MSELoss()

    total_loss, total_px_err, n_batches = 0.0, 0.0, 0
    with torch.set_grad_enabled(train):
        pbar = tqdm(loader, desc=desc, unit="batch", leave=False)
        for batch in pbar:
            x = batch["corner_input"].to(device)
            y = batch["corners_norm"].to(device)

            if train: optimizer.zero_grad()

            if args.approach == "A":
                pred = model(x)
                loss = loss_l1(pred, y)
                pred_for_metric = pred
            else:
                # APPROACH B FIX: Combine Heatmap MSE + Coordinate L1
                H, W = x.shape[-2:]
                target_heatmaps = make_gaussian_heatmaps(y, (H, W), sigma=args.heatmap_sigma)
                pred_heatmaps = model(x)
                
                loss_hm = loss_mse(pred_heatmaps, target_heatmaps)
                loss_coords = loss_l1(soft_argmax_corners(pred_heatmaps), y)
                
                loss = loss_hm + (0.1 * loss_coords) # The magic fix!

                pred_for_metric = hard_argmax_corners(pred_heatmaps.detach())

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            total_px_err += corner_pixel_error(pred_for_metric.detach(), y, args.corner_input_size)
            n_batches += 1
            pbar.set_postfix(loss=f"{total_loss / n_batches:.4f}", px_err=f"{total_px_err / n_batches:.2f}")

    return total_loss / max(n_batches, 1), total_px_err / max(n_batches, 1)

def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(args.out_dir, exist_ok=True)
    train_ds, val_ds, _ = build_datasets(args.scans_dir, args.backgrounds_dir, rectified_size=(args.rectified_size, args.rectified_size), samples_per_epoch=args.samples_per_epoch, val_test_size=args.val_test_size, split_seed=args.seed)
    train_ds.corner_input_size = (args.corner_input_size, args.corner_input_size)
    val_ds.corner_input_size = (args.corner_input_size, args.corner_input_size)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = CornerRegressor(args.base_channels).to(device) if args.approach == "A" else CornerHeatmapUNet(args.base_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_loss = float("inf")
    epochs_without_improvement = 0
    ckpt_path = os.path.join(args.out_dir, f"corners_{args.approach.lower()}_best.pt")

    history = {"train_loss": [], "val_loss": [], "train_px_err": [], "val_px_err": []}

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_px = run_epoch(model, train_loader, optimizer, device, args, True, f"Epoch {epoch} [train]")
        val_loss, val_px = run_epoch(model, val_loader, optimizer, device, args, False, f"Epoch {epoch} [val]")
        
        history["train_loss"].append(train_loss); history["val_loss"].append(val_loss)
        history["train_px_err"].append(train_px); history["val_px_err"].append(val_px)

        print(f"[{epoch:03d}/{args.epochs}] train_loss={train_loss:.4f} train_px={train_px:.1f} | val_loss={val_loss:.4f} val_px={val_px:.1f} | {time.time()-t0:.1f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save({"model_state": model.state_dict(), "approach": args.approach, "base_channels": args.base_channels, "corner_input_size": args.corner_input_size, "heatmap_sigma": args.heatmap_sigma if args.approach == "B" else None, "epoch": epoch}, ckpt_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience: break

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(history["train_loss"], label="train"); ax1.plot(history["val_loss"], label="val"); ax1.set_title("Loss"); ax1.legend()
    ax2.plot(history["train_px_err"], label="train"); ax2.plot(history["val_px_err"], label="val"); ax2.set_title("Corner Error (px)"); ax2.legend()
    plt.savefig(os.path.join(args.out_dir, f"corners_{args.approach.lower()}_curves.png"))

if __name__ == "__main__":
    main()