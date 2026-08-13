"""
evaluate_triplets_local.py
----------------------------
Section 3.3 Qualitative Evaluation (Local Computer Version)
Generates 3-image side-by-side comparison triplets:
  [ 1. Raw Rectified (Ground Truth Corners) | 2. AI Model Output | 3. CamScanner Reference ]

Usage Example:
  python evaluate_triplets_local.py \
    --ckpt ./models/enhance_best_nodropout.pt \
    --images-dir ./data/real_photos \
    --ref-dir ./data/reference_scans \
    --annotations ./data/annotations/_annotations.coco.json \
    --out-dir ./outputs/Task1_Triplets
"""

from __future__ import annotations
import os
import sys
import argparse
import cv2
import numpy as np
import torch


def parse_args():
    p = argparse.ArgumentParser(description="Task 1: Generate Qualitative Comparison Triplets")
    p.add_argument("--ckpt", default="../models/enhance_best_nodropout.pt",
                   help="Path to trained Enhancement model checkpoint (.pt)")
    p.add_argument("--src-dir", default="./src",
                   help="Path to directory containing model_enhance.py and real_annotations.py")
    p.add_argument("--images-dir", default="../data/real_photos",
                   help="Directory containing real smartphone photos")
    p.add_argument("--ref-dir", default="../data/reference_scans",
                   help="Directory containing commercial app reference scans (CamScanner)")
    p.add_argument("--annotations", default="../data/annotations/_annotations.coco.json",
                   help="Path to Roboflow COCO export JSON file")
    p.add_argument("--out-dir", default="../outputs/Task1_Triplets",
                   help="Directory to save the generated triplet images")
    p.add_argument("--infer-size", type=int, default=1024,
                   help="Resolution for image warping and model inference (e.g. 1024)")
    p.add_argument("--device", default=None,
                   help="Device to run inference on ('cuda', 'cpu', or 'mps')")
    return p.parse_args()


# Parse args early to set import search path
args = parse_args()

# Dynamically add source folder to Python path
src_path = os.path.abspath(args.src_dir)
if os.path.exists(src_path) and src_path not in sys.path:
    sys.path.insert(0, src_path)

# Import model and annotation loader
try:
    from model_enhance import EnhancementUNet
    from real_annotations import load_roboflow_coco
except ModuleNotFoundError as e:
    print(f"\n❌ Could not find source python modules in '{src_path}'.")
    print("Please specify the correct source directory using '--src-dir /path/to/src'\n")
    raise e


def imread_exif_correct(path: str) -> np.ndarray | None:
    """Reads an image and applies EXIF orientation correction for smartphone photos."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    try:
        import PIL.Image as PILImage
        with PILImage.open(path) as pil_img:
            exif = pil_img._getexif()
            if exif:
                orientation = exif.get(274)
                if orientation == 3: img = cv2.rotate(img, cv2.ROTATE_180)
                elif orientation == 6: img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                elif orientation == 8: img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    except Exception:
        pass
    return img


def rectify_image(img: np.ndarray, corners_norm: np.ndarray, target_size: int) -> np.ndarray:
    """Warps document using normalized corner coordinates [0, 1]."""
    h, w = img.shape[:2]
    corners_px = corners_norm * np.array([w, h], dtype=np.float32)
    dst_pts = np.array([
        [0, 0],
        [target_size - 1, 0],
        [target_size - 1, target_size - 1],
        [0, target_size - 1]
    ], dtype=np.float32)
    M = cv2.getPerspectiveTransform(corners_px.astype(np.float32), dst_pts)
    return cv2.warpPerspective(img, M, (target_size, target_size))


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
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Load Enhancement Model
    print(f"\n[1] Loading Enhancement Model: '{args.ckpt}'")
    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(f"Checkpoint not found at '{args.ckpt}'")

    checkpoint = torch.load(args.ckpt, map_location=device)
    ckpt_args = checkpoint.get("args", {})

    if isinstance(ckpt_args, dict):
        base_channels = ckpt_args.get("base_channels", 32)
        depth = ckpt_args.get("depth", 4)
        use_dropout = ckpt_args.get("use_dropout", False)
    else:
        base_channels, depth, use_dropout = 32, 4, False

    # Check filename string fallback for dropout status
    fn_lower = os.path.basename(args.ckpt).lower()
    if ("dropout" in fn_lower) and ("nodropout" not in fn_lower) and ("no_dropout" not in fn_lower):
        use_dropout = True

    print(f"    -> Configuration: base_channels={base_channels}, depth={depth}, dropout={use_dropout}")
    model = EnhancementUNet(base_channels=base_channels, depth=depth, use_dropout=use_dropout).to(device)
    
    state_dict = checkpoint.get("model_state", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()

    # 2. Load Roboflow Annotations
    print(f"\n[2] Loading Annotations from: '{args.annotations}'")
    if not os.path.exists(args.annotations):
        raise FileNotFoundError(f"Roboflow annotations JSON not found at '{args.annotations}'")

    records = load_roboflow_coco(args.annotations)
    print(f"    -> Loaded {len(records)} annotated document photos.")

    # 3. Process each photo
    print(f"\n[3] Generating 3-Image Triplets at {args.infer_size}x{args.infer_size} resolution...\n")
    count = 0

    for rec in records:
        # Load the Roboflow image file first to ensure strict aspect-ratio matching
        img_path = os.path.join(args.images_dir, rec.file_name)
        if not os.path.exists(img_path):
            img_path = os.path.join(args.images_dir, rec.original_name)

        ref_path = os.path.join(args.ref_dir, rec.original_name)

        raw_img = imread_exif_correct(img_path)
        ref_img = cv2.imread(ref_path)

        if raw_img is None:
            print(f"  ⚠️ Could not read raw image: '{img_path}'")
            continue

        # A. Rectify input photo using Roboflow corners
        rectified_bgr = rectify_image(raw_img, rec.corners_norm, args.infer_size)

        # B. AI Model Enhancement
        tensor_in = cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2RGB)
        tensor_in = np.transpose(tensor_in.astype(np.float32) / 255.0, (2, 0, 1))
        tensor_in = torch.from_numpy(tensor_in).unsqueeze(0).to(device)

        with torch.no_grad():
            tensor_out = model(tensor_in)

        pred_rgb = tensor_out.squeeze(0).cpu().numpy()
        pred_rgb = np.transpose(pred_rgb, (1, 2, 0))
        ai_bgr = cv2.cvtColor(np.clip(pred_rgb * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

        # C. Format Commercial Reference (CamScanner)
        if ref_img is not None:
            ref_bgr = cv2.resize(ref_img, (args.infer_size, args.infer_size), interpolation=cv2.INTER_AREA)
        else:
            ref_bgr = np.zeros_like(ai_bgr)

        # D. Add Title Labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(rectified_bgr, "1. Raw Rectified", (30, 60), font, 1.4, (0, 0, 255), 3)
        cv2.putText(ai_bgr, "2. AI Output", (30, 60), font, 1.4, (0, 255, 0), 3)
        if ref_img is not None:
            cv2.putText(ref_bgr, "3. CamScanner", (30, 60), font, 1.4, (255, 0, 0), 3)

        # E. Stitch horizontally and save
        triplet = np.hstack([rectified_bgr, ai_bgr, ref_bgr])
        out_filename = f"triplet_{rec.original_name}"
        out_path = os.path.join(args.out_dir, out_filename)
        cv2.imwrite(out_path, triplet, [cv2.IMWRITE_JPEG_QUALITY, 100])

        print(f"  ✓ Saved: {out_filename}")
        count += 1

    print(f"\n========================================================")
    print(f"🎉 Successfully generated {count} comparison triplets.")
    print(f"Saved to: {os.path.abspath(args.out_dir)}")
    print(f"========================================================")


if __name__ == "__main__":
    main()