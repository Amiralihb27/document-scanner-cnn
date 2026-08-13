"""
compare_dropout_ocr_local.py
------------------------------
Section 3.3 & Section 6: OCR Readability & Regularization Evaluation (Local Version)

Compares 4 document states using Tesseract OCR:
  1. Raw Rectified Photo
  2. Baseline Model Output (No Dropout)
  3. Regularized Model Output (With Dropout)
  4. Commercial App Reference Scan (CamScanner)
"""

from __future__ import annotations
import os
import sys
import argparse
import csv
import cv2
import numpy as np
import torch
import pytesseract


def parse_args():
    p = argparse.ArgumentParser(description="Task 1: OCR Readability & Dropout Comparison")
    p.add_argument("--baseline-ckpt", default="../models/enhance_best_nodropout.pt",
                   help="Path to trained baseline model checkpoint (No Dropout)")
    p.add_argument("--dropout-ckpt", default="../models/enhance_dropout_p005.pt",
                   help="Path to trained regularized model checkpoint (With Dropout)")
    p.add_argument("--src-dir", default=".",
                   help="Path to directory containing model_enhance.py and real_annotations.py")
    p.add_argument("--images-dir", default="../data/real_photos",
                   help="Directory containing real smartphone photos")
    p.add_argument("--ref-dir", default="../data/reference_scans",
                   help="Directory containing CamScanner reference scans")
    p.add_argument("--annotations-json", default="../data/annotations/_annotations.coco.json",
                   help="Path to Roboflow COCO export JSON file")
    p.add_argument("--out-dir", default="../outputs/OCR_Results",
                   help="Directory where CSV report will be saved")
    p.add_argument("--infer-size", type=int, default=1024,
                   help="Square pixel resolution for warping and model inference (e.g. 1024)")
    p.add_argument("--tesseract-cmd", default=r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                   help="Path to tesseract executable")
    p.add_argument("--device", default=None,
                   help="Device to run inference on ('cuda', 'cpu', or 'mps')")
    return p.parse_args()


# 1. Parse Arguments First
args = parse_args()

# 2. Windows Auto-Detection for Tesseract OCR Engine
default_win_tesseract = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(args.tesseract_cmd):
    pytesseract.pytesseract.tesseract_cmd = args.tesseract_cmd
elif os.path.exists(default_win_tesseract):
    pytesseract.pytesseract.tesseract_cmd = default_win_tesseract

# 3. Add Source Path for Custom Modules
src_path = os.path.abspath(args.src_dir)
if os.path.exists(src_path) and src_path not in sys.path:
    sys.path.insert(0, src_path)

# 4. Import Model Modules
try:
    from model_enhance import EnhancementUNet
    from real_annotations import load_roboflow_coco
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


def rectify_image(img: np.ndarray, corners_px: np.ndarray, target_size: int) -> np.ndarray:
    """Warps document using normalized corner coordinates [0, 1]."""
    dst_pts = np.array([
        [0, 0], [target_size - 1, 0],
        [target_size - 1, target_size - 1], [0, target_size - 1]
    ], dtype=np.float32)
    M = cv2.getPerspectiveTransform(corners_px.astype(np.float32), dst_pts)
    return cv2.warpPerspective(img, M, (target_size, target_size))


def run_ocr(img: np.ndarray) -> tuple[int, float]:
    """Runs Tesseract OCR and returns (Total Words Extracted, Average Confidence %)."""
    try:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        data = pytesseract.image_to_data(rgb, output_type=pytesseract.Output.DICT)
        confs = [int(data['conf'][i]) for i in range(len(data['text'])) if data['text'][i].strip() and int(data['conf'][i]) >= 0]
        words = [data['text'][i].strip() for i in range(len(data['text'])) if data['text'][i].strip() and int(data['conf'][i]) >= 0]
        return len(words), float(np.mean(confs)) if confs else 0.0
    except Exception as e:
        print(f"    ⚠️ OCR Error: {e}")
        return 0, 0.0


def load_and_run_model(ckpt_path: str, device: torch.device, tensor_in: torch.Tensor) -> np.ndarray:
    """Smart-loads checkpoint and executes forward inference."""
    checkpoint = torch.load(ckpt_path, map_location=device)
    ckpt_args = checkpoint.get("args", {})

    if isinstance(ckpt_args, dict) and "use_dropout" in ckpt_args:
        use_dropout = ckpt_args["use_dropout"]
        base_channels = ckpt_args.get("base_channels", 32)
        depth = ckpt_args.get("depth", 4)
    elif "use_dropout" in checkpoint:
        use_dropout = checkpoint["use_dropout"]
        base_channels = checkpoint.get("base_channels", 32)
        depth = checkpoint.get("depth", 4)
    else:
        fn_lower = os.path.basename(ckpt_path).lower()
        use_dropout = ("dropout" in fn_lower) and ("nodropout" not in fn_lower) and ("no_dropout" not in fn_lower)
        base_channels, depth = 32, 4

    model = EnhancementUNet(base_channels=base_channels, depth=depth, use_dropout=use_dropout).to(device)
    model.load_state_dict(checkpoint.get("model_state", checkpoint))
    model.eval()

    with torch.no_grad():
        tensor_out = model(tensor_in)

    pred_rgb = tensor_out.squeeze(0).cpu().numpy()
    pred_rgb = np.transpose(pred_rgb, (1, 2, 0))
    return cv2.cvtColor(np.clip(pred_rgb * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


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

    if not os.path.exists(args.annotations_json):
        raise FileNotFoundError(f"Annotations JSON not found at '{args.annotations_json}'")

    records = load_roboflow_coco(args.annotations_json)
    results = []

    print(f"\nEvaluating {len(records)} document photos side-by-side with Tesseract OCR...\n")

    for rec in records:
        img_path = os.path.join(args.images_dir, rec.original_name)
        if not os.path.exists(img_path):
            img_path = os.path.join(args.images_dir, rec.file_name)

        raw_img = imread_exif_correct(img_path)
        ref_img = cv2.imread(os.path.join(args.ref_dir, rec.original_name))

        if raw_img is None:
            print(f"  ⚠️ Could not read image: '{img_path}'")
            continue

        h, w = raw_img.shape[:2]
        corners_px = rec.corners_norm * np.array([w, h], dtype=np.float32)

        # 1. Rectify Raw Input Photo
        rectified_bgr = rectify_image(raw_img, corners_px, args.infer_size)

        # 2. Prepare Input Tensor
        rect_rgb = cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2RGB)
        tensor_in = np.transpose(rect_rgb.astype(np.float32) / 255.0, (2, 0, 1))
        tensor_in = torch.from_numpy(tensor_in).unsqueeze(0).to(device)

        # 3. Run Baseline Model (No Dropout)
        baseline_bgr = load_and_run_model(args.baseline_ckpt, device, tensor_in)

        # 4. Run Regularized Model (With Dropout)
        dropout_bgr = load_and_run_model(args.dropout_ckpt, device, tensor_in)

        # Landscape Orientation Fix for 13.jpg
        if rec.original_name == "13.jpg" or rec.file_name == "13.jpg":
            rectified_bgr = cv2.rotate(rectified_bgr, cv2.ROTATE_90_CLOCKWISE)
            baseline_bgr = cv2.rotate(baseline_bgr, cv2.ROTATE_90_CLOCKWISE)
            dropout_bgr = cv2.rotate(dropout_bgr, cv2.ROTATE_90_CLOCKWISE)
            if ref_img is not None:
                ref_img = cv2.rotate(ref_img, cv2.ROTATE_90_CLOCKWISE)

        # 5. Run OCR across all 4 document states
        raw_w, raw_c = run_ocr(rectified_bgr)
        base_w, base_c = run_ocr(baseline_bgr)
        drop_w, drop_c = run_ocr(dropout_bgr)
        ref_w, ref_c = run_ocr(ref_img) if ref_img is not None else (0, 0.0)

        results.append({
            "File": rec.original_name,
            "Raw_Words": raw_w, "Raw_Conf%": round(raw_c, 1),
            "Baseline_Words": base_w, "Baseline_Conf%": round(base_c, 1),
            "Dropout_Words": drop_w, "Dropout_Conf%": round(drop_c, 1),
            "Ref_Words": ref_w, "Ref_Conf%": round(ref_c, 1)
        })
        print(f"  ✓ Processed: {rec.original_name}")

    if not results:
        print("\n❌ No images were successfully processed.")
        return

    # =========================================================================
    # 📊 PRINT SECTION 3.3 & 6 SIDE-BY-SIDE OCR EVALUATION TABLE
    # =========================================================================
    print("\n" + "=" * 115)
    print("                         TASK 1 REGULARIZATION EFFECT: SIDE-BY-SIDE OCR EVALUATION")
    print("=" * 115)
    header = f"{'Document':<14}{'Raw Words':<12}{'Raw Conf%':<12}{'Base Words':<12}{'Base Conf%':<12}{'Drop Words':<12}{'Drop Conf%':<12}{'Ref Words':<12}{'Ref Conf%'}"
    print(header)
    print("-" * 115)

    for r in results:
        print(f"{r['File']:<14}{r['Raw_Words']:<12}{r['Raw_Conf%']:<12}{r['Baseline_Words']:<12}{r['Baseline_Conf%']:<12}{r['Dropout_Words']:<12}{r['Dropout_Conf%']:<12}{r['Ref_Words']:<12}{r['Ref_Conf%']}")

    print("-" * 115)

    # Calculate overall averages
    def mean_val(key): return round(np.mean([x[key] for x in results]), 1)
    print(f"{'OVERALL AVERAGE':<14}{mean_val('Raw_Words'):<12}{mean_val('Raw_Conf%'):<12}{mean_val('Baseline_Words'):<12}{mean_val('Baseline_Conf%'):<12}{mean_val('Dropout_Words'):<12}{mean_val('Dropout_Conf%'):<12}{mean_val('Ref_Words'):<12}{mean_val('Ref_Conf%')}")
    print("=" * 115)

    # Save CSV Report
    out_csv = os.path.join(args.out_dir, "task1_dropout_ocr_comparison.csv")
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\n✅ Comparison CSV report successfully saved to:\n   {os.path.abspath(out_csv)}")


if __name__ == "__main__":
    main()