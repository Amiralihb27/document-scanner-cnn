"""
evaluate_corners.py
---------------------
Section 5.3: compare Approach A (direct regression) vs Approach B (heatmap
regression) on identical data, using:
  - mean / median corner localization error (pixels, at corner_input_size)
  - success rate: fraction of samples where the WORST of the 4 predicted
    corners is within --success-threshold pixels of ground truth (a single
    badly-placed corner silently flips/rotates the downstream homography --
    see ROADMAP.md's "Corner order matters everywhere" gotcha -- so success
    should be judged on the worst corner, not the average).

Usage:
    python evaluate_corners.py --checkpoint-a ../outputs/corners_a_best.pt \
                                 --checkpoint-b ../outputs/corners_b_best.pt

You can also pass just one checkpoint to evaluate a single approach.
"""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import build_datasets                        # <- adjust if renamed
from model_corners_regress import CornerRegressor
from model_corners_heatmap import CornerHeatmapUNet, hard_argmax_corners, soft_argmax_corners


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scans-dir", default="../data/scans")
    p.add_argument("--backgrounds-dir", default="../data/backgrounds")
    p.add_argument("--rectified-size", type=int, default=256)
    p.add_argument("--val-test-size", type=int, default=150)
    p.add_argument("--checkpoint-a", default=None, help="Path to Approach A's best.pt")
    p.add_argument("--checkpoint-b", default=None, help="Path to Approach B's best.pt")
    p.add_argument("--extraction", choices=["hard", "soft"], default="hard",
                    help="Approach B only: how to read coordinates off the heatmap.")
    p.add_argument("--success-threshold", type=float, default=10.0,
                    help="Pixels, at corner_input_size resolution.")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-json", default="../outputs/corners_eval.json")
    return p.parse_args()


def per_sample_corner_errors(pred_norm: torch.Tensor, target_norm: torch.Tensor,
                              ref_size: int) -> torch.Tensor:
    """(B, 4) per-corner pixel distances, kept un-averaged so success rate can
    use the WORST corner per sample rather than an average that could hide
    one badly-placed corner behind three good ones."""
    diff = (pred_norm - target_norm).view(-1, 4, 2) * ref_size
    return torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)  # (B, 4)


@torch.no_grad()
def evaluate_model(model, loader, device, approach: str, corner_input_size: int,
                    extraction: str = "hard") -> dict:
    model.eval()
    all_errors = []

    for batch in tqdm(loader, desc=f"Evaluating approach {approach}", unit="batch"):
        x = batch["corner_input"].to(device)
        y = batch["corners_norm"].to(device)

        if approach == "A":
            pred = model(x)
        else:
            heatmaps = model(x)
            pred = soft_argmax_corners(heatmaps) if extraction == "soft" else hard_argmax_corners(heatmaps)

        errors = per_sample_corner_errors(pred, y, corner_input_size)  # (B, 4)
        all_errors.append(errors.cpu())

    all_errors = torch.cat(all_errors, dim=0)  # (N, 4)
    worst_per_sample = all_errors.max(dim=1).values
    return {
        "mean_corner_error_px": all_errors.mean().item(),
        "median_corner_error_px": all_errors.median().item(),
        "worst_per_sample": worst_per_sample,  # used for success rate below
    }


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    if not args.checkpoint_a and not args.checkpoint_b:
        raise ValueError("Pass at least one of --checkpoint-a / --checkpoint-b")

    # corner_input_size must match what the checkpoint was trained with --
    # read it back rather than assuming, in case you changed it between runs.
    ref_ckpt = torch.load(args.checkpoint_a or args.checkpoint_b, map_location="cpu")
    corner_size_px = ref_ckpt["corner_input_size"]
    corner_size = (corner_size_px, corner_size_px)
    rect_size = (args.rectified_size, args.rectified_size)

    _, val_ds, test_ds = build_datasets(
        args.scans_dir, args.backgrounds_dir, rectified_size=rect_size,
        samples_per_epoch=1, val_test_size=args.val_test_size, split_seed=args.seed,
    )
    val_ds.corner_input_size = corner_size
    test_ds.corner_input_size = corner_size

    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    results = {}

    if args.checkpoint_a:
        ckpt = torch.load(args.checkpoint_a, map_location=device)
        model_a = CornerRegressor(base_channels=ckpt["base_channels"]).to(device)
        model_a.load_state_dict(ckpt["model_state"])
        results["A"] = {
            "val": evaluate_model(model_a, val_loader, device, "A", corner_size_px),
            "test": evaluate_model(model_a, test_loader, device, "A", corner_size_px),
        }

    if args.checkpoint_b:
        ckpt = torch.load(args.checkpoint_b, map_location=device)
        model_b = CornerHeatmapUNet(base_channels=ckpt["base_channels"]).to(device)
        model_b.load_state_dict(ckpt["model_state"])
        results["B"] = {
            "val": evaluate_model(model_b, val_loader, device, "B", corner_size_px, args.extraction),
            "test": evaluate_model(model_b, test_loader, device, "B", corner_size_px, args.extraction),
        }

    print(f"\n{'Approach':<10}{'Split':<8}{'Mean err (px)':<16}{'Median err (px)':<18}{'Success rate':<14}")
    print("-" * 66)
    summary = {}
    for approach, splits in results.items():
        summary[approach] = {}
        for split_name, r in splits.items():
            success = (r["worst_per_sample"] <= args.success_threshold).float().mean().item()
            print(f"{approach:<10}{split_name:<8}{r['mean_corner_error_px']:<16.2f}"
                  f"{r['median_corner_error_px']:<18.2f}{success:<14.2%}")
            summary[approach][split_name] = {
                "mean_corner_error_px": r["mean_corner_error_px"],
                "median_corner_error_px": r["median_corner_error_px"],
                "success_rate": success,
            }

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump({"success_threshold_px": args.success_threshold, "results": summary}, f, indent=2)
    print(f"\nSaved summary to {os.path.abspath(args.out_json)}")

    if "A" in summary and "B" in summary:
        a_test = summary["A"]["test"]["mean_corner_error_px"]
        b_test = summary["B"]["test"]["mean_corner_error_px"]
        winner = "A (direct regression)" if a_test < b_test else "B (heatmap regression)"
        print(f"\nOn the synthetic test set, {winner} has the lower mean corner error "
              f"({min(a_test, b_test):.2f}px vs {max(a_test, b_test):.2f}px). Check this "
              f"against the prediction you wrote down beforehand -- and remember synthetic-"
              f"test performance and real-photo generalization are different questions; "
              f"Section 6's dropout ablation is where the generalization comparison actually happens.")


if __name__ == "__main__":
    main()