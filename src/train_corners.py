"""
train_corners.py
------------------
Section 5 & 6 training loop for BOTH corner-detection approaches.
MERGED FILE (replaces train_corners.py + train_corners_dropout.py).

Changes vs. your previous version:
  1. --use-dropout works for BOTH approaches now (previously only Approach A
     had a dropout switch; Approach B's dropout was never actually wired up).
  2. AdamW, with weight_decay ONLY applied when --use-dropout is set (see
     compliance note in main() below) -- your baseline runs (no --use-dropout)
     use weight_decay=0, which makes AdamW mathematically identical to plain
     Adam, satisfying "baseline must contain neither dropout nor weight
     decay." Weight decay only turns on together with dropout, as the
     Section 6 regularized pass.
  3. ReduceLROnPlateau scheduler on val_loss, so training doesn't stall at a
     fixed LR once it plateaus -- cheap accuracy win, no architecture change.
  4. Every epoch also evaluates a small FROZEN TRAIN subset (same mechanism
     `dataset.py` already gives you for the enhancement task via
     build_frozen_eval_dataset) alongside val. This is what actually tells
     you overfitting vs. underfitting instead of guessing:
       - train_px << val_px  -> overfitting -> increase dropout/weight_decay,
         or the model has more capacity than your ~40 scans support.
       - train_px ~= val_px, both high -> underfitting -> the model isn't
         powerful enough / hasn't converged / needs more epochs or capacity.
     This gap is logged every epoch, saved in the history json, and printed
     as a verdict at the end of training.
  5. Approach B now uses soft_argmax for the reported pixel-error metric
     (previously hard_argmax, which has no sub-pixel precision and is more
     sensitive to secondary peaks) and a coordinate-loss weight schedule
     (see model_corners_heatmap.coord_loss_weight_schedule) instead of a
     flat 0.1 multiplier that let heatmap MSE dominate.
"""
import argparse, os, time, json, shutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import build_datasets, build_frozen_eval_dataset
from model_corners_regress import CornerRegressor
from model_corners_heatmap import (
    CornerHeatmapUNet, make_gaussian_heatmaps, soft_argmax_corners,
    coord_loss_weight_schedule,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--approach", choices=["A", "B"], required=True)
    p.add_argument("--scans-dir", default="../data/scans")
    p.add_argument("--backgrounds-dir", default="../data/backgrounds")
    p.add_argument("--out-dir", default="../outputs")
    p.add_argument("--corner-input-size", type=int, default=384)
    p.add_argument("--rectified-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--samples-per-epoch", type=int, default=1000)
    p.add_argument("--val-test-size", type=int, default=150)
    p.add_argument("--train-eval-size", type=int, default=150,
                    help="Frozen train-subset size used only to measure overfitting, "
                         "not used for gradient updates.")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--base-channels", type=int, default=16)
    p.add_argument("--heatmap-base-channels", type=int, default=32)
    p.add_argument("--use-dropout", action="store_true", help="Enable dropout (Section 6), both approaches")
    p.add_argument("--spatial-dropout-p", type=float, default=0.05,
                    help="Dropout2d rate in CornerRegressor's last two conv stages (Approach A only).")
    p.add_argument("--fc-dropout-p", type=float, default=0.1,
                    help="Dropout rate in CornerRegressor's FC head (Approach A only).")
    p.add_argument("--heatmap-sigma", type=float, default=6.0)
    p.add_argument("--coord-warmup-epochs", type=int, default=3)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="v3", help="Version suffix appended to all saved filenames.")
    p.add_argument("--drive-ckpt-dir", default=None,
                    help="If set, copy the checkpoint+history here immediately after EVERY "
                         "improvement (not just at process exit). Point this at a "
                         "Drive-mounted path so a hard Colab crash never loses more than "
                         "one epoch of progress.")
    p.add_argument("--resume-from", default=None,
                    help="Path to a checkpoint saved by this script. Resumes model AND "
                         "optimizer state, continuing the epoch count and best_val_loss "
                         "instead of restarting from epoch 1 with fresh random weights.")
    return p.parse_args()


def corner_pixel_error(pred_norm, target_norm, ref_size):
    diff = (pred_norm - target_norm).view(-1, 4, 2) * ref_size
    return torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8).mean().item()


def run_epoch(model, loader, optimizer, device, args, train: bool, epoch: int, desc: str = ""):
    model.train() if train else model.eval()
    loss_l1 = nn.L1Loss()
    loss_mse = nn.MSELoss()

    total_loss, total_px_err, n_batches = 0.0, 0.0, 0
    with torch.set_grad_enabled(train):
        pbar = tqdm(loader, desc=desc, unit="batch", leave=False)
        for batch in pbar:
            x = batch["corner_input"].to(device)
            y = batch["corners_norm"].to(device)

            if train:
                optimizer.zero_grad()

            if args.approach == "A":
                pred = model(x)
                loss = loss_l1(pred, y)
                pred_for_metric = pred
            else:
                H, W = x.shape[-2:]
                target_heatmaps = make_gaussian_heatmaps(y, (H, W), sigma=args.heatmap_sigma)
                pred_heatmaps = model(x)

                loss_hm = loss_mse(pred_heatmaps, target_heatmaps)
                coords = soft_argmax_corners(pred_heatmaps)
                loss_coords = loss_l1(coords, y)
                coord_w = coord_loss_weight_schedule(epoch, args.coord_warmup_epochs)
                loss = loss_hm + coord_w * loss_coords

                pred_for_metric = coords.detach()

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            total_px_err += corner_pixel_error(pred_for_metric.detach(), y, args.corner_input_size)
            n_batches += 1
            pbar.set_postfix(loss=f"{total_loss / n_batches:.4f}", px_err=f"{total_px_err / n_batches:.2f}")

    return total_loss / max(n_batches, 1), total_px_err / max(n_batches, 1)


@torch.no_grad()
def eval_only(model, loader, device, args):
    """Like run_epoch(train=False) but with no optimizer/scheduler side effects.
    Used for the frozen-train-subset overfitting check."""
    return run_epoch(model, loader, optimizer=None, device=device, args=args,
                      train=False, epoch=args.epochs, desc="[train-subset eval]")


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(args.out_dir, exist_ok=True)
    train_ds, val_ds, _ = build_datasets(
        args.scans_dir, args.backgrounds_dir,
        rectified_size=(args.rectified_size, args.rectified_size),
        samples_per_epoch=args.samples_per_epoch,
        val_test_size=args.val_test_size, split_seed=args.seed,
    )
    train_ds.corner_input_size = (args.corner_input_size, args.corner_input_size)
    val_ds.corner_input_size = (args.corner_input_size, args.corner_input_size)

    # Frozen subset drawn from TRAIN scans, generated/cached exactly like val/test,
    # used ONLY to measure train-vs-val gap (overfitting), never for gradients.
    train_eval_ds = build_frozen_eval_dataset(
        train_ds.scan_paths, train_ds.background_paths,
        rectified_size=(args.rectified_size, args.rectified_size),
        size=args.train_eval_size, seed=args.seed + 777,
    )
    train_eval_ds.corner_input_size = (args.corner_input_size, args.corner_input_size)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               drop_last=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers)
    train_eval_loader = DataLoader(train_eval_ds, batch_size=args.batch_size, shuffle=False,
                                    num_workers=args.num_workers)

    if args.approach == "A":
        model = CornerRegressor(base_channels=args.base_channels,
                                 use_dropout=args.use_dropout,
                                 spatial_dropout_p=args.spatial_dropout_p,
                                 fc_dropout_p=args.fc_dropout_p).to(device)
    else:
        model = CornerHeatmapUNet(base_channels=args.heatmap_base_channels,
                                   use_dropout=args.use_dropout).to(device)

    # COMPLIANCE FIX: your course document requires baseline (Section 3.1/5)
    # models to contain NEITHER dropout NOR weight decay -- regularization
    # is only supposed to appear in the Section 6 pass. Weight decay is now
    # tied to --use-dropout: 0.0 for baseline runs (plain Adam, matching a
    # from-scratch, unregularized baseline), args.weight_decay only when
    # --use-dropout is passed (the Section 6 regularized pass, where
    # dropout AND weight decay are introduced together).
    effective_weight_decay = args.weight_decay if args.use_dropout else 0.0
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=effective_weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4)

    tag = f"{args.approach.lower()}" + ("_dropout" if args.use_dropout else "") + f"_{args.tag}"
    ckpt_path = os.path.join(args.out_dir, f"corners_{tag}_best.pt")
    history_path = os.path.join(args.out_dir, f"corners_{tag}_history.json")

    best_val_loss = float("inf")
    epochs_without_improvement = 0
    history = {"train_loss": [], "val_loss": [], "train_px_err": [], "val_px_err": [],
               "train_subset_px_err": [], "overfit_gap_px": [], "lr": []}
    start_epoch = 1

    if args.resume_from and os.path.exists(args.resume_from):
        print(f"Resuming from {args.resume_from} ...")
        ckpt = torch.load(args.resume_from, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        best_val_loss = ckpt.get("best_val_loss", ckpt.get("val_px_err", float("inf")))
        start_epoch = ckpt.get("epoch", 0) + 1
        if os.path.exists(history_path):
            with open(history_path) as f:
                history = json.load(f)
        print(f"Resumed at epoch {start_epoch}, best_val_loss so far = {best_val_loss:.4f}")

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_loss, train_px = run_epoch(model, train_loader, optimizer, device, args,
                                          True, epoch, f"Epoch {epoch} [train]")
        val_loss, val_px = run_epoch(model, val_loader, optimizer, device, args,
                                      False, epoch, f"Epoch {epoch} [val]")
        # Frozen-train-subset eval (no grad, eval mode) -- the actual overfitting signal.
        _, train_subset_px = eval_only(model, train_eval_loader, device, args)
        gap = val_px - train_subset_px

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_px_err"].append(train_px)
        history["val_px_err"].append(val_px)
        history["train_subset_px_err"].append(train_subset_px)
        history["overfit_gap_px"].append(gap)
        history["lr"].append(current_lr)

        print(f"[{epoch:03d}/{args.epochs}] train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} | train_subset_px={train_subset_px:.2f} "
              f"val_px={val_px:.2f} test-gap={gap:+.2f}px | lr={current_lr:.2e} "
              f"| {time.time()-t0:.1f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save({
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "approach": args.approach,
                "use_dropout": args.use_dropout,
                "base_channels": args.base_channels if args.approach == "A" else args.heatmap_base_channels,
                "corner_input_size": args.corner_input_size,
                "heatmap_sigma": args.heatmap_sigma if args.approach == "B" else None,
                "epoch": epoch,
                "best_val_loss": best_val_loss,
                "val_px_err": val_px,
                "train_subset_px_err": train_subset_px,
            }, ckpt_path)

            # Write history to disk every improvement too (cheap, and means
            # a crash right after this point still leaves a resumable state).
            with open(history_path, "w") as f:
                json.dump(history, f, indent=2)

            # Crash-safety: copy straight to Drive NOW, not after the whole
            # training run finishes. A hard Colab crash (not a clean
            # interrupt) skips any "copy at the end" logic entirely -- this
            # is the only way to guarantee Drive has the latest improvement.
            if args.drive_ckpt_dir:
                os.makedirs(args.drive_ckpt_dir, exist_ok=True)
                shutil.copy(ckpt_path, args.drive_ckpt_dir)
                shutil.copy(history_path, args.drive_ckpt_dir)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping at epoch {epoch} (no val improvement for {args.patience} epochs).")
                break

    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    # ---- End-of-training overfitting verdict ----
    final_gap = history["overfit_gap_px"][-1]
    final_train_px = history["train_subset_px_err"][-1]
    print("\n=== Overfitting check ===")
    print(f"Final frozen-train-subset px error: {final_train_px:.2f}px")
    print(f"Final val px error:                 {history['val_px_err'][-1]:.2f}px")
    print(f"Gap (val - train):                  {final_gap:+.2f}px")
    if final_train_px < 5.0 and final_gap > 5.0:
        print("VERDICT: Likely OVERFITTING -- train error is low but val is much higher. "
              "Increase --use-dropout / weight-decay, or the model has more capacity "
              "than your scan diversity supports.")
    elif final_train_px > 10.0 and final_gap < 3.0:
        print("VERDICT: Likely UNDERFITTING -- train and val error are both high and close "
              "together. Train longer, increase capacity (--base-channels), or lower LR "
              "decay too aggressive early on.")
    else:
        print("VERDICT: No strong over/underfitting signal from this gap alone -- "
              "compare against real-photo error too (see evaluate_corners.py).")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(history["train_loss"], label="train")
    ax1.plot(history["val_loss"], label="val")
    ax1.set_title("Loss"); ax1.legend()
    ax2.plot(history["train_subset_px_err"], label="train (frozen subset)")
    ax2.plot(history["val_px_err"], label="val")
    ax2.set_title("Corner Error (px) -- overfitting check"); ax2.legend()
    plt.savefig(os.path.join(args.out_dir, f"corners_{tag}_curves.png"))
    print(f"\nSaved checkpoint: {ckpt_path}")
    print(f"Saved history:    {history_path}")
    print(f"Saved curves:     corners_{tag}_curves.png")


if __name__ == "__main__":
    main()