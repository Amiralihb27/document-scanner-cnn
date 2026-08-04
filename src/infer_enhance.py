"""
infer_enhance.py
-----------------
Takes your real smartphone photos, flattens (rectifies) them using your
Roboflow annotated corners, runs them through your trained `enhance_best.pt`
checkpoint, and saves a side-by-side comparison.

Supports resolution-independent inference (--infer-size) so high-resolution
phone photos retain crisp, readable text after model processing.
"""
import os
import argparse
import cv2
import numpy as np
import torch

from model_enhance import EnhancementUNet
from real_annotations import load_roboflow_coco


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="../outputs/enhance_best.pt", 
                    help="Path to your trained checkpoint")
    p.add_argument("--annotations-json", default="../data/annotations/_annotations.coco.json",
                    help="Path to your Roboflow COCO JSON export")
    p.add_argument("--images-dir", default="../data/real_photos",
                    help="Folder containing your raw smartphone photos")
    p.add_argument("--out-dir", default="../outputs/inference_results",
                    help="Where to save the clean outputs")
    p.add_argument("--infer-size", type=int, default=1024,
                    help="Resolution for inference warping (e.g., 1024 for crisp, readable text)")
    p.add_argument("--device", default=None)
    return p.parse_args()


def find_image_path(images_dir: str, rec) -> str | None:
    """Try the original filename first, then Roboflow's renamed export filename."""
    for candidate in (rec.original_name, rec.file_name):
        p = os.path.join(images_dir, candidate)
        if os.path.exists(p):
            return p
    return None


def rectify_image(img: np.ndarray, corners_px: np.ndarray, target_size: int) -> np.ndarray:
    """Warp the tilted document in the photo into a flat, square rectangle."""
    dst_pts = np.array([
        [0, 0],
        [target_size - 1, 0],
        [target_size - 1, target_size - 1],
        [0, target_size - 1]
    ], dtype=np.float32)
    M = cv2.getPerspectiveTransform(corners_px.astype(np.float32), dst_pts)
    rectified = cv2.warpPerspective(img, M, (target_size, target_size))
    return rectified


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Load checkpoint and self-configure architecture metadata
    print(f"Loading checkpoint from: {args.model_path}")
    checkpoint = torch.load(args.model_path, map_location=device)
    ckpt_args = checkpoint.get("args", {})
    base_channels = ckpt_args.get("base_channels", 32)
    depth = ckpt_args.get("depth", 4)

    print(f"Loaded architecture configuration: base_channels={base_channels}, depth={depth}")
    model = EnhancementUNet(base_channels=base_channels, depth=depth).to(device)

    state = checkpoint["model_state"] if "model_state" in checkpoint else checkpoint
    model.load_state_dict(state)
    model.eval()

    # 2. Load real photo annotations
    records = load_roboflow_coco(args.annotations_json)
    print(f"Loaded {len(records)} real photo annotations for testing.")

    # 3. Process each real photo
    for rec in records:
        img_path = find_image_path(args.images_dir, rec)
        if img_path is None:
            print(f"  [Skip] Could not find {rec.original_name} or {rec.file_name} in {args.images_dir}")
            continue
        raw_img = cv2.imread(img_path)
        if raw_img is None:
            print(f"  [Skip] Could not read image {img_path}")
            continue

        # Rescale normalized corner coordinates against actual loaded image dimensions
        h, w = raw_img.shape[:2]
        corners_px_actual = rec.corners_norm * np.array([w, h], dtype=np.float32)

        # A. Warp image into flat square at high inference resolution
        rectified_bgr = rectify_image(raw_img, corners_px_actual, args.infer_size)

        # B. Convert to PyTorch format [RGB, normalized [0,1], Shape: (1, 3, H, W)]
        rect_rgb = cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2RGB)
        tensor_in = np.transpose(rect_rgb.astype(np.float32) / 255.0, (2, 0, 1))
        tensor_in = torch.from_numpy(tensor_in).unsqueeze(0).to(device)

        # C. Run AI inference
        with torch.no_grad():
            tensor_out = model(tensor_in)

        # D. Convert output tensor back to OpenCV BGR image
        pred_rgb = tensor_out.squeeze(0).cpu().numpy()
        pred_rgb = np.transpose(pred_rgb, (1, 2, 0))  # CHW -> HWC
        pred_bgr = cv2.cvtColor(np.clip(pred_rgb * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

        # E. Stitch input and output side-by-side for comparison
        comparison = np.hstack([rectified_bgr, pred_bgr])

        out_path = os.path.join(args.out_dir, f"clean_{rec.original_name}")
        cv2.imwrite(out_path, comparison)
        print(f"  Saved clean result to: {out_path}")

    print(f"\nInference complete! Results saved to: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()