import argparse, os, time, torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import build_datasets, build_preloaded_datasets
from model_enhance import EnhancementUNet
from losses import EnhancementLoss

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scans-dir", default="../data/scans")
    p.add_argument("--backgrounds-dir", default="../data/backgrounds")
    p.add_argument("--out-dir", default="../outputs")
    p.add_argument("--pool-dir", default=None)
    p.add_argument("--rectified-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--samples-per-epoch", type=int, default=1000)
    p.add_argument("--val-test-size", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--use-dropout", action="store_true", help="Enable Dropout for Section 6") # NEW
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--patience", type=int, default=8)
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
            if train: optimizer.zero_grad()
            pred = model(x)
            loss, components = loss_fn(pred, y)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item()
            for k in total_components: total_components[k] += components[k]
            n_batches += 1
            pbar.set_postfix(avg_loss=f"{total_loss / n_batches:.4f}")
    return total_loss / max(n_batches, 1), {k: v / max(n_batches, 1) for k, v in total_components.items()}

def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    if args.pool_dir: train_ds, val_ds, test_ds = build_preloaded_datasets(args.pool_dir)
    else: train_ds, val_ds, test_ds = build_datasets(args.scans_dir, args.backgrounds_dir, rectified_size=(args.rectified_size, args.rectified_size), samples_per_epoch=args.samples_per_epoch, val_test_size=args.val_test_size, split_seed=args.seed)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=True, pin_memory=True, prefetch_factor=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    # Pass dropout flag to model
    model = EnhancementUNet(base_channels=args.base_channels, depth=args.depth, use_dropout=args.use_dropout).to(device)
    loss_fn = EnhancementLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    epochs_since_improvement = 0
    ckpt_path = os.path.join(args.out_dir, "enhance_best.pt")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_comp = run_epoch(model, train_loader, loss_fn, optimizer, device, train=True, desc=f"Epoch {epoch}/{args.epochs} [train]")
        val_loss, val_comp = run_epoch(model, val_loader, loss_fn, optimizer, device, train=False, desc=f"Epoch {epoch}/{args.epochs} [val]")
        history["train_loss"].append(train_loss); history["val_loss"].append(val_loss)
        print(f"[{epoch:03d}/{args.epochs}] train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_since_improvement = 0
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "val_loss": val_loss, "args": vars(args)}, ckpt_path)
        else:
            epochs_since_improvement += 1
            if epochs_since_improvement >= args.patience: break

if __name__ == "__main__": main()