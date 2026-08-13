from __future__ import annotations
import os
import argparse
import cv2
import numpy as np
import torch
    

from model_corners_regress import CornerRegressor
from model_corners_heatmap import CornerHeatmapUNet, soft_argmax_corners
from model_enhance import EnhancementUNet



def parse_args():
    p = argparse.ArgumentParser(description=" End-to-End Document Scanner Inference Pipeline")
    p.add_argument("--corner-model", default="../models/corners_a_dropout_v4_best.pt",
                   help="Path to trained Task 2 corner detection model checkpoint")
    p.add_argument("--enhance-model", default="../models/enhance_best_nodropout.pt",
                   help="Path to trained Task 1 document enhancement model checkpoint")
    p.add_argument("--images-dir", default="../data/TA_Images",
                   help="Folder containing input document photos")
    p.add_argument("--out-dir", default="../data/TA_Outputs",
                   help="Directory where output folders will be created")
    p.add_argument("--infer-size", type=int, default=1024,
                   help="Square pixel resolution for rectified crop and enhancement inference (e.g. 1024)")
    p.add_argument("--device", default=None,
                   help="Device to run inference on ('cuda', 'cpu', or 'mps')")
    return p.parse_args()


def imread_exif_correct(path: str) -> np.ndarray | None:
    """Reads an image from disk and corrects smartphone EXIF orientation."""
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


def sort_corners_clockwise(pts: np.ndarray) -> np.ndarray:
    """Enforces consistent TL, TR, BR, BL order to prevent warped hourglass crops."""
    c = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    order = np.argsort(angles)
    pts = pts[order]
    tl_idx = np.argmin(pts[:, 0] + pts[:, 1])
    return np.roll(pts, -tl_idx, axis=0)


def rectify_image(img: np.ndarray, corners_px: np.ndarray, target_size: int) -> np.ndarray:
    """Warp the document quad into a flat, square crop."""
    h, w = img.shape[:2]
    dst_pts = np.array([
        [0, 0],
        [target_size - 1, 0],
        [target_size - 1, target_size - 1],
        [0, target_size - 1]
    ], dtype=np.float32)
    M = cv2.getPerspectiveTransform(corners_px.astype(np.float32), dst_pts)
    return cv2.warpPerspective(img, M, (target_size, target_size))


def main():
    args = parse_args()
    
    # Device selection (CUDA GPU -> Apple Silicon MPS -> CPU)
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
        
    print(f"Using device: {device}")

    # Validate input image folder
    if not os.path.exists(args.images_dir):
        raise FileNotFoundError(f"Input image directory not found: '{args.images_dir}'")

    corner_filename = os.path.basename(args.corner_model)
    enhance_filename = os.path.basename(args.enhance_model)

    # Output subfolder creation
    combo_name = f"{corner_filename.replace('.pt', '')}___AND___{enhance_filename.replace('.pt', '')}"
    out_base = os.path.join(args.out_dir, combo_name)
    out_corners = os.path.join(out_base, "1_Corners_Visualized")
    out_crops = os.path.join(out_base, "2_Rectified_Crops")
    out_enhanced = os.path.join(out_base, "3_Enhanced_Final")

    for d in [out_corners, out_crops, out_enhanced]:
        os.makedirs(d, exist_ok=True)

    # ---------------------------------------------------------
    # 1. SMART LOAD TASK 2 MODEL (Corner Detector)
    # ---------------------------------------------------------
    print(f"\n[1] Loading Task 2 Corner Detector: '{args.corner_model}'")
    if not os.path.exists(args.corner_model):
        raise FileNotFoundError(f"Corner model checkpoint not found at '{args.corner_model}'")
        
    corner_ckpt = torch.load(args.corner_model, map_location=device)
    approach = corner_ckpt.get("approach", "A" if "_a_" in corner_filename.lower() else "B")
    use_dropout_corner = corner_ckpt.get("use_dropout", "dropout" in corner_filename.lower() and "nodropout" not in corner_filename.lower())
    corner_input_size = corner_ckpt.get("corner_input_size", 384)

    if approach == "A":
        print(f"    -> Approach A (Direct Regression) | Dropout={use_dropout_corner}")
        base_channels = corner_ckpt.get("base_channels", 16)
        corner_model = CornerRegressor(base_channels=base_channels, use_dropout=use_dropout_corner)
    else:
        print(f"    -> Approach B (Heatmap U-Net) | Dropout={use_dropout_corner}")
        base_channels = corner_ckpt.get("base_channels", 32)
        corner_model = CornerHeatmapUNet(base_channels=base_channels, use_dropout=use_dropout_corner)

    corner_model.load_state_dict(corner_ckpt.get("model_state", corner_ckpt))
    corner_model.to(device).eval()

    # 2. SMART LOAD TASK 1 MODEL (Enhancement U-Net)
    print(f"\n[2] Loading Task 1 Enhancement Network: '{args.enhance_model}'")
    if not os.path.exists(args.enhance_model):
        raise FileNotFoundError(f"Enhancement model checkpoint not found at '{args.enhance_model}'")

    enhance_ckpt = torch.load(args.enhance_model, map_location=device)
    enhance_args = enhance_ckpt.get("args", {})
    
    if isinstance(enhance_args, dict) and "use_dropout" in enhance_args:
        use_dropout_enh = enhance_args["use_dropout"]
        base_ch_enh = enhance_args.get("base_channels", 32)
        depth_enh = enhance_args.get("depth", 4)
    elif "use_dropout" in enhance_ckpt:
        use_dropout_enh = enhance_ckpt["use_dropout"]
        base_ch_enh = enhance_ckpt.get("base_channels", 32)
        depth_enh = enhance_ckpt.get("depth", 4)
    else:
        fn_lower = enhance_filename.lower()
        use_dropout_enh = ("dropout" in fn_lower) and ("nodropout" not in fn_lower) and ("no_dropout" not in fn_lower)
        base_ch_enh, depth_enh = 32, 4

    print(f"    -> Configuration: base_channels={base_ch_enh}, depth={depth_enh}, dropout={use_dropout_enh}")
    enhance_model = EnhancementUNet(base_channels=base_ch_enh, depth=depth_enh, use_dropout=use_dropout_enh)
    enhance_model.load_state_dict(enhance_ckpt.get("model_state", enhance_ckpt))
    enhance_model.to(device).eval()

    # 3. RUN END-TO-END INFERENCE
    valid_exts = (".jpg", ".jpeg", ".png", ".bmp")
    img_files = [f for f in os.listdir(args.images_dir) if f.lower().endswith(valid_exts)]
    print(f"\n[3] Found {len(img_files)} images in '{args.images_dir}'. Starting inference...\n")

    count = 0
    for fname in sorted(img_files):
        img_path = os.path.join(args.images_dir, fname)
        raw_img = imread_exif_correct(img_path)
        if raw_img is None:
            print(f"  [Skip] Could not read '{fname}'")
            continue

        h_orig, w_orig = raw_img.shape[:2]

        # --- A. Predict Corners ---
        resized_corner = cv2.resize(raw_img, (corner_input_size, corner_input_size), interpolation=cv2.INTER_AREA)
        tensor_corner = torch.from_numpy(np.transpose(resized_corner.astype(np.float32) / 255.0, (2, 0, 1))).unsqueeze(0).to(device)

        with torch.no_grad():
            raw_out = corner_model(tensor_corner)
            if approach == "A":
                pred_norm = raw_out.cpu().numpy().reshape(4, 2)
            else:
                pred_norm = soft_argmax_corners(raw_out).cpu().numpy().reshape(4, 2)

        pred_px = sort_corners_clockwise(pred_norm * np.array([w_orig, h_orig], dtype=np.float32))

        # --- B. Save Corner Overlay ---
        vis_img = raw_img.copy()
        cv2.polylines(vis_img, [pred_px.astype(int)], isClosed=True, color=(0, 255, 0), thickness=4)
        for pt in pred_px.astype(int):
            cv2.circle(vis_img, tuple(pt), max(10, int(max(h_orig, w_orig) * 0.01)), (0, 0, 255), -1)
        cv2.imwrite(os.path.join(out_corners, f"corners_{fname}"), vis_img)

        # --- C. Rectify Image ---
        rectified_bgr = rectify_image(raw_img, pred_px, args.infer_size)
        cv2.imwrite(os.path.join(out_crops, f"crop_{fname}"), rectified_bgr)

        # --- D. Enhance Document ---
        rect_rgb = cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2RGB)
        tensor_enhance = torch.from_numpy(np.transpose(rect_rgb.astype(np.float32) / 255.0, (2, 0, 1))).unsqueeze(0).to(device)

        with torch.no_grad():
            pred_rgb = enhance_model(tensor_enhance).squeeze(0).cpu().numpy()

        enhanced_bgr = cv2.cvtColor(np.clip(np.transpose(pred_rgb, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(out_enhanced, f"enhanced_{fname}"), enhanced_bgr)

        print(f"  ✓ Processed: {fname}")
        count += 1

    print(f"\n========================================================")
    print(f"✅ Finished processing {count} images.")
    print(f"Outputs written to: {os.path.abspath(out_base)}")
    print(f"  - Corners:  {os.path.abspath(out_corners)}")
    print(f"  - Crops:    {os.path.abspath(out_crops)}")
    print(f"  - Enhanced: {os.path.abspath(out_enhanced)}")
    print(f"========================================================")



# python pipeline_e2e_local.py \
#   --corner-model ./models/corners_a_dropout_v4_best.pt \
#   --enhance-model ./models/enhance_best_nodropout.pt \
#   --images-dir ./TA_Images \
#   --out-dir ./TA_Outputs

if __name__ == "__main__":
    main()