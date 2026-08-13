"""
infer_corners_local.py
------------------------
Task 2: Four-Corner Detection Local Inference Script.

Loads ANY trained Task 2 corner model (Approach A or Approach B, w/ or w/o dropout),
predicts 4 normalized corner coordinates from raw smartphone photos, scales them
back to original image resolution, and draws visual corner overlays.

Usage Examples:
  # 1. Run with default settings:
  python infer_corners_local.py

  # 2. Test Approach A (Direct Regression):
  python infer_corners_local.py --model ./models/corners_a_dropout_v3_best.pt --images-dir ./data/real_photos

  # 3. Test Approach B (Heatmap U-Net):
  python infer_corners_local.py --model ./models/corners_b_dropout_v4_best.pt --images-dir ./data/real_photos
"""

from __future__ import annotations
import os
import sys
import argparse
import cv2
import numpy as np
import torch


def parse_args():
    p = argparse.ArgumentParser(description="Task 2: Corner Detection Inference Script")
    p.add_argument("--model", default="../models/corners_b_dropout_v4_best.pt",
                   help="Path to trained Task 2 model checkpoint (.pt)")
    p.add_argument("--src-dir", default="./src",
                   help="Path to directory containing model_corners_regress.py and model_corners_heatmap.py")
    p.add_argument("--images-dir", default="../data/real_photos",
                   help="Directory containing raw document photos")
    p.add_argument("--out-dir", default="../outputs/corners_inference",
                   help="Directory where output visualization images will be saved")
    p.add_argument("--corner-size", type=int, default=384,
                   help="Square pixel resolution for model input (e.g. 384)")
    p.add_argument("--device", default=None,
                   help="Device to run inference on ('cuda', 'cpu', or 'mps')")
    return p.parse_args()


# Parse args early to set import search path
args = parse_args()

# Dynamically add source folder to Python path
src_path = os.path.abspath(args.src_dir)
if os.path.exists(src_path) and src_path not in sys.path:
    sys.path.insert(0, src_path)

# Import Task 2 model architectures
try:
    from model_corners_regress import CornerRegressor
    from model_corners_heatmap import CornerHeatmapUNet, soft_argmax_corners
except ModuleNotFoundError as e:
    print(f"\n❌ Could not find model files in '{src_path}'.")
    print("Please specify the correct source path using '--src-dir /path/to/src'\n")
    raise e


def imread_exif_correct(path: str) -> np.ndarray | None:
    """Reads an image from disk and corrects smartphone EXIF rotation."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    try:
        import PIL.Image as PILImage
        with PILImage.open(path) as pil_img:
            exif = pil_img._getexif()
            if exif is not None:
                orientation = exif.get(274)
                if orientation == 3: img = cv2.rotate(img, cv2.ROTATE_180)
                elif orientation == 6: img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                elif orientation == 8: img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    except Exception:
        pass
    return img


def sort_corners_clockwise(pts: np.ndarray) -> np.ndarray:
    """Enforces consistent TL, TR, BR, BL order to prevent warped/crossed polyline shapes."""
    c = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    order = np.argsort(angles)
    pts = pts[order]
    tl_idx = np.argmin(pts[:, 0] + pts[:, 1])
    return np.roll(pts, -tl_idx, axis=0)


def main():
    # Set device (CUDA GPU -> Apple Silicon MPS -> CPU)
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")

    # Validate paths
    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Model checkpoint not found at '{args.model}'")
    if not os.path.exists(args.images_dir):
        raise FileNotFoundError(f"Image directory not found at '{args.images_dir}'")

    # Dynamic folder naming based on model filename
    model_filename = os.path.basename(args.model).replace(".pt", "")
    out_dir = os.path.join(args.out_dir, model_filename)
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load Checkpoint and Auto-Detect Architecture
    print(f"\n[1] Loading Checkpoint: '{args.model}'")
    ckpt = torch.load(args.model, map_location=device)

    approach = ckpt.get("approach", "A" if "_a_" in model_filename.lower() else "B")
    use_dropout = ckpt.get("use_dropout", "dropout" in model_filename.lower() and "nodropout" not in model_filename.lower())
    corner_size = ckpt.get("corner_input_size", args.corner_size)

    if approach == "A":
        print(f"    -> Detected Approach A (Direct Regression) | Dropout={use_dropout}")
        base_channels = ckpt.get("base_channels", 16)
        model = CornerRegressor(base_channels=base_channels, use_dropout=use_dropout)
    else:
        print(f"    -> Detected Approach B (Heatmap U-Net) | Dropout={use_dropout}")
        base_channels = ckpt.get("base_channels", 32)
        model = CornerHeatmapUNet(base_channels=base_channels, use_dropout=use_dropout)

    state_dict = ckpt.get("model_state", ckpt)
    model.load_state_dict(state_dict)
    model.to(device).eval()

    # 2. Process Input Images
    valid_exts = (".jpg", ".jpeg", ".png", ".bmp")
    files = [f for f in os.listdir(args.images_dir) if f.lower().endswith(valid_exts)]
    print(f"\n[2] Processing {len(files)} photos from '{args.images_dir}'...\n")

    count = 0
    for fname in sorted(files):
        img_path = os.path.join(args.images_dir, fname)
        raw_img = imread_exif_correct(img_path)
        if raw_img is None:
            print(f"  ⚠️ Could not read '{fname}'")
            continue

        h_orig, w_orig = raw_img.shape[:2]

        # A. Preprocess: Resize & Normalize RGB -> CHW Tensor
        resized = cv2.resize(raw_img, (corner_size, corner_size), interpolation=cv2.INTER_AREA)
        tensor_in = torch.from_numpy(np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))).unsqueeze(0).to(device)

        # B. Predict Corners
        with torch.no_grad():
            raw_out = model(tensor_in)
            if approach == "A":
                pred_norm = raw_out.cpu().numpy().reshape(4, 2)
            else:
                pred_norm = soft_argmax_corners(raw_out).cpu().numpy().reshape(4, 2)

        # C. Map Normalized Coordinates back to Full Resolution & Sort Clockwise
        pred_px = pred_norm * np.array([w_orig, h_orig], dtype=np.float32)
        pred_sorted = sort_corners_clockwise(pred_px)

        # D. Draw High-Resolution Overlay
        vis_img = raw_img.copy()
        pts_poly = pred_sorted.astype(np.int32).reshape(-1, 1, 2)

        # Scale line thickness and circle radius relative to photo resolution
        line_thickness = max(3, int(max(h_orig, w_orig) * 0.003))
        circle_radius = max(10, int(max(h_orig, w_orig) * 0.01))

        # Green quad boundary + Red corner dots
        cv2.polylines(vis_img, [pts_poly], isClosed=True, color=(0, 255, 0), thickness=line_thickness)
        
        corner_labels = ["TL", "TR", "BR", "BL"]
        colors = [(0, 0, 255), (0, 0, 255), (0, 0, 255), (0, 0, 255)] # Red dots

        for idx, (pt, label) in enumerate(zip(pred_sorted.astype(np.int32), corner_labels)):
            p_tuple = tuple(pt)
            cv2.circle(vis_img, p_tuple, circle_radius, colors[idx], -1)
            cv2.putText(vis_img, label, (p_tuple[0] + circle_radius, p_tuple[1] - circle_radius),
                        cv2.FONT_HERSHEY_SIMPLEX, max(0.8, max(h_orig, w_orig) * 0.0008), (255, 255, 255), 3)

        # Save Visualized Photo
        out_path = os.path.join(out_dir, f"detected_{fname}")
        cv2.imwrite(out_path, vis_img)
        print(f"  ✓ Saved: {os.path.basename(out_path)}")
        count += 1

    print(f"\n========================================================")
    print(f"✅ Successfully processed {count} images.")
    print(f"Outputs written to: {os.path.abspath(out_dir)}")
    print(f"========================================================")


if __name__ == "__main__":
    main()