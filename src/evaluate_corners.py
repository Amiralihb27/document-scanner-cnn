"""
evaluate_corners.py
--------------------
One script that:
  1. Loads a checkpoint (Approach A w/ or w/o dropout, Approach B) saved by
     the updated train_corners.py.
  2. Reports mean/median px error + success rate (<=10px worst-corner) on
     frozen TRAIN subset, VAL, and TEST -- so you get the overfitting signal
     (train vs val gap) in the same table as your normal metrics.
  3. Runs inference on your REAL annotated photos (via real_annotations.py --
     adjust the import block below if your function names differ), draws the
     predicted vs ground-truth corner overlay, and saves PNGs.
  4. Writes everything to --out-dir, which you point at a Google-Drive-mounted
     path so results persist across Colab sessions (see bottom of this file
     for the one-line mount snippet).

Usage (Colab):
    from google.colab import drive
    drive.mount('/content/drive')

    !python evaluate_corners.py \
        --approach A --ckpt ../outputs/corners_a_best.pt \
        --scans-dir ../data/scans --backgrounds-dir ../data/backgrounds \
        --real-photos-dir ../data/real_photos \
        --annotations ../data/annotations/_annotations.coco.json \
        --out-dir /content/drive/MyDrive/docscanner_eval/approach_a
"""
from __future__ import annotations
import argparse, os, json
import numpy as np
import cv2
import torch

from dataset import build_datasets, build_frozen_eval_dataset
from model_corners_regress import CornerRegressor
from model_corners_heatmap import CornerHeatmapUNet, soft_argmax_corners


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--approach", choices=["A", "B"], required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--scans-dir", default="../data/scans")
    p.add_argument("--backgrounds-dir", default="../data/backgrounds")
    p.add_argument("--real-photos-dir", default="../data/real_photos")
    p.add_argument("--annotations", default="../data/annotations/_annotations.coco.json")
    p.add_argument("--out-dir", required=True,
                    help="Point this at a Drive-mounted path, e.g. "
                         "/content/drive/MyDrive/docscanner_eval/approach_a")
    p.add_argument("--corner-input-size", type=int, default=384)
    p.add_argument("--rectified-size", type=int, default=256)
    p.add_argument("--val-test-size", type=int, default=150)
    p.add_argument("--train-eval-size", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--success-thresh-px", type=float, default=10.0)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="v3", help="Version suffix, used only in printed labels/filenames.")
    return p.parse_args()


def load_model(args, device):
    ckpt = torch.load(args.ckpt, map_location=device)
    if args.approach == "A":
        model = CornerRegressor(base_channels=ckpt.get("base_channels", 16),
                                 use_dropout=ckpt.get("use_dropout", False))
    else:
        model = CornerHeatmapUNet(base_channels=ckpt.get("base_channels", 32),
                                   use_dropout=ckpt.get("use_dropout", False))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt


@torch.no_grad()
def predict_batch(model, x, approach):
    if approach == "A":
        return model(x)
    else:
        heatmaps = model(x)
        return soft_argmax_corners(heatmaps)


def corner_errors_px(pred_norm: np.ndarray, target_norm: np.ndarray, ref_size: float):
    """Per-sample: (mean corner err, worst corner err), both in px on a ref_size canvas."""
    diff = (pred_norm - target_norm).reshape(-1, 4, 2) * ref_size
    per_corner = np.sqrt((diff ** 2).sum(axis=-1) + 1e-8)   # (N, 4)
    mean_err = per_corner.mean(axis=1)                       # (N,)
    worst_err = per_corner.max(axis=1)                       # (N,)
    return mean_err, worst_err


@torch.no_grad()
def eval_split(model, dataset, args, device, split_name: str):
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    all_pred, all_tgt = [], []
    for batch in loader:
        x = batch["corner_input"].to(device)
        y = batch["corners_norm"].numpy()
        pred = predict_batch(model, x, args.approach).cpu().numpy()
        all_pred.append(pred)
        all_tgt.append(y)
    all_pred = np.concatenate(all_pred, axis=0)
    all_tgt = np.concatenate(all_tgt, axis=0)

    mean_err, worst_err = corner_errors_px(all_pred, all_tgt, args.corner_input_size)
    success_rate = float((worst_err <= args.success_thresh_px).mean())

    return {
        "split": split_name,
        "n_samples": int(len(mean_err)),
        "mean_err_px": float(mean_err.mean()),
        "median_err_px": float(np.median(mean_err)),
        "success_rate": success_rate,
    }


def sort_corners_clockwise(pts: np.ndarray) -> np.ndarray:
    """TL, TR, BR, BL ordering via centroid-angle sort (matches infer_corners.py)."""
    c = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    order = np.argsort(angles)
    pts = pts[order]
    # rotate so the point with smallest x+y (closest to top-left) is first
    tl_idx = np.argmin(pts[:, 0] + pts[:, 1])
    return np.roll(pts, -tl_idx, axis=0)


def draw_overlay(img_bgr: np.ndarray, pred_px: np.ndarray, gt_px: np.ndarray | None,
                  save_path: str):
    out = img_bgr.copy()
    pred_px = sort_corners_clockwise(pred_px.astype(np.float32)).astype(np.int32)
    cv2.polylines(out, [pred_px], isClosed=True, color=(0, 0, 255), thickness=3)  # red = predicted
    for pt in pred_px:
        cv2.circle(out, tuple(pt), 6, (0, 0, 255), -1)
    if gt_px is not None:
        gt_px = sort_corners_clockwise(gt_px.astype(np.float32)).astype(np.int32)
        cv2.polylines(out, [gt_px], isClosed=True, color=(0, 255, 0), thickness=2)  # green = ground truth
    cv2.imwrite(save_path, out)


def try_load_real_annotations(annotations_path: str):
    """
    Adjust this block if your real_annotations.py exposes different names.
    Expected return: dict {filename: (4,2) float32 array of normalized [0,1] corners in TL,TR,BR,BL order}.
    Falls back to None (predictions still get drawn, just without a GT overlay/error number)
    if the file/module isn't available -- so this script never hard-fails on that piece.
    """
    try:
        from real_annotations import load_corner_annotations  # your existing parser
        return load_corner_annotations(annotations_path)
    except Exception as e:
        print(f"[warn] Could not load real annotations via real_annotations.py ({e}). "
              f"Real-photo overlays will be drawn without ground truth / error numbers.")
        return None


@torch.no_grad()
def eval_real_photos(model, args, device, out_dir):
    real_dir = args.real_photos_dir
    if not os.path.isdir(real_dir):
        print(f"[warn] real-photos-dir not found: {real_dir} -- skipping real-photo eval.")
        return []

    ann = try_load_real_annotations(args.annotations)
    results = []
    overlay_dir = os.path.join(out_dir, "real_photo_overlays")
    os.makedirs(overlay_dir, exist_ok=True)

    exts = (".jpg", ".jpeg", ".png")
    files = sorted(f for f in os.listdir(real_dir) if f.lower().endswith(exts))

    for fname in files:
        path = os.path.join(real_dir, fname)
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        size = args.corner_input_size
        resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1)))
        x = x.unsqueeze(0).to(device)

        pred_norm = predict_batch(model, x, args.approach).cpu().numpy().reshape(4, 2)
        pred_px_full = pred_norm * np.array([w - 1, h - 1])

        gt_px_full = None
        err_px = None
        if ann is not None and fname in ann:
            gt_norm = np.asarray(ann[fname]).reshape(4, 2)
            gt_px_full = gt_norm * np.array([w - 1, h - 1])
            # Sort BOTH sets of corners the same way before diffing -- the
            # model's TL/TR/BR/BL training order and the Roboflow polygon's
            # winding order aren't guaranteed to start at the same corner,
            # so an index-for-index diff without this can silently compare
            # e.g. predicted-TL against ground-truth-BR.
            pred_sorted = sort_corners_clockwise(pred_px_full.astype(np.float32))
            gt_sorted = sort_corners_clockwise(gt_px_full.astype(np.float32))
            diff = pred_sorted - gt_sorted
            err_px = float(np.sqrt((diff ** 2).sum(axis=-1)).mean())

        save_path = os.path.join(overlay_dir, f"pred_{fname}")
        draw_overlay(img, pred_px_full, gt_px_full, save_path)
        results.append({"file": fname, "mean_err_px_fullres": err_px})

    return results


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    model, ckpt = load_model(args, device)
    print(f"Loaded checkpoint from epoch {ckpt.get('epoch')}, "
          f"use_dropout={ckpt.get('use_dropout')}, approach={args.approach}")

    train_ds, val_ds, test_ds = build_datasets(
        args.scans_dir, args.backgrounds_dir,
        rectified_size=(args.rectified_size, args.rectified_size),
        samples_per_epoch=1,  # unused for val/test/frozen-train building here
        val_test_size=args.val_test_size, split_seed=args.seed,
    )
    train_eval_ds = build_frozen_eval_dataset(
        train_ds.scan_paths, train_ds.background_paths,
        rectified_size=(args.rectified_size, args.rectified_size),
        size=args.train_eval_size, seed=args.seed + 777,
    )
    for ds in (train_eval_ds, val_ds, test_ds):
        ds.corner_input_size = (args.corner_input_size, args.corner_input_size)

    table = [
        eval_split(model, train_eval_ds, args, device, "train (frozen subset)"),
        eval_split(model, val_ds, args, device, "val"),
        eval_split(model, test_ds, args, device, "test"),
    ]

    print(f"\n{'Split':<24}{'Mean err (px)':<16}{'Median err (px)':<18}{'Success rate':<14}")
    print("-" * 72)
    for row in table:
        print(f"{row['split']:<24}{row['mean_err_px']:<16.2f}{row['median_err_px']:<18.2f}"
              f"{row['success_rate']*100:<14.2f}")

    train_px = table[0]["mean_err_px"]
    val_px = table[1]["mean_err_px"]
    gap = val_px - train_px
    print(f"\nOverfitting gap (val - train_subset): {gap:+.2f}px")
    if train_px < 5.0 and gap > 5.0:
        verdict = "Likely OVERFITTING (train much better than val)."
    elif train_px > 10.0 and gap < 3.0:
        verdict = "Likely UNDERFITTING (train and val both high, close together)."
    else:
        verdict = "No strong over/underfitting signal from synthetic split gap alone."
    print(f"Verdict: {verdict}")

    real_results = eval_real_photos(model, args, device, args.out_dir)
    if real_results:
        errs = [r["mean_err_px_fullres"] for r in real_results if r["mean_err_px_fullres"] is not None]
        if errs:
            print(f"\nReal-photo mean corner error (full-res px): {np.mean(errs):.1f} "
                  f"over {len(errs)} annotated photos")
            print("If this is MUCH worse than the synthetic 'test' row above (not just "
                  "val/train), that gap is the real generalization problem -- it means "
                  "synthetic degradations aren't covering something real photos have "
                  "(lighting, lens distortion, background clutter, etc.), independent of "
                  "over/underfitting on synthetic data.")

    summary = {
        "tag": args.tag,
        "checkpoint": args.ckpt,
        "approach": args.approach,
        "use_dropout": ckpt.get("use_dropout"),
        "synthetic_eval": table,
        "overfit_gap_px": gap,
        "verdict": verdict,
        "real_photo_results": real_results,
    }
    summary_path = os.path.join(args.out_dir, f"eval_summary_{args.tag}.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved full summary to {summary_path}")
    print(f"Saved real-photo overlays to {os.path.join(args.out_dir, 'real_photo_overlays')}")


if __name__ == "__main__":
    main()