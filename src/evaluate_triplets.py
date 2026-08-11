import os, argparse
import cv2
import numpy as np
import torch

from model_enhance import EnhancementUNet
from real_annotations import load_roboflow_coco

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="Path to Baseline model in Drive")
    p.add_argument("--images-dir", default="../data/real_photos")
    p.add_argument("--ref-dir", default="../data/reference_scans")
    p.add_argument("--annotations", default="../data/annotations/_annotations.coco.json")
    p.add_argument("--out-dir", default="/content/drive/MyDrive/Task1_Triplets_Baseline")
    p.add_argument("--infer-size", type=int, default=1024)
    return p.parse_args()

def imread_exif_correct(path: str) -> np.ndarray | None:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None: return None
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
    h, w = img.shape[:2]
    corners_px = corners_norm * np.array([w, h], dtype=np.float32)
    dst_pts = np.array([[0, 0], [target_size - 1, 0], [target_size - 1, target_size - 1], [0, target_size - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(corners_px.astype(np.float32), dst_pts)
    return cv2.warpPerspective(img, M, (target_size, target_size))

def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Load Baseline Model (force use_dropout=False)
    print(f"Loading Baseline Model: {args.ckpt}")
    checkpoint = torch.load(args.ckpt, map_location=device)
    ckpt_args = checkpoint.get("args", {})
    base_channels = ckpt_args.get("base_channels", 32) if isinstance(ckpt_args, dict) else 32
    depth = ckpt_args.get("depth", 4) if isinstance(ckpt_args, dict) else 4
    
    model = EnhancementUNet(base_channels=base_channels, depth=depth, use_dropout=False).to(device)
    model.load_state_dict(checkpoint.get("model_state", checkpoint))
    model.eval()

    # 2. Load Annotations
    records = load_roboflow_coco(args.annotations)
    print(f"Loaded {len(records)} annotations.")
    
    # 3. Process Images
    count = 0
    for rec in records:
        img_path = os.path.join(args.images_dir, rec.original_name)
        if not os.path.exists(img_path):
            img_path = os.path.join(args.images_dir, rec.file_name)
            
        ref_path = os.path.join(args.ref_dir, rec.original_name)

        raw_img = imread_exif_correct(img_path)
        ref_img = cv2.imread(ref_path)

        if raw_img is None: continue
        
        # Rectify based strictly on JSON annotations (No hardcoding!)
        rectified_bgr = rectify_image(raw_img, rec.corners_norm, args.infer_size)

        # AI Enhancement
        tensor_in = cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2RGB)
        tensor_in = np.transpose(tensor_in.astype(np.float32) / 255.0, (2, 0, 1))
        tensor_in = torch.from_numpy(tensor_in).unsqueeze(0).to(device)

        with torch.no_grad():
            tensor_out = model(tensor_in)

        pred_rgb = tensor_out.squeeze(0).cpu().numpy()
        pred_rgb = np.transpose(pred_rgb, (1, 2, 0))
        ai_bgr = cv2.cvtColor(np.clip(pred_rgb * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

        # Format Reference
        ref_bgr = cv2.resize(ref_img, (args.infer_size, args.infer_size)) if ref_img is not None else np.zeros_like(ai_bgr)

        # Text Labels
        cv2.putText(rectified_bgr, "1. Raw Rectified", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
        cv2.putText(ai_bgr, "2. AI Output (Baseline)", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 4)
        if ref_img is not None:
            cv2.putText(ref_bgr, "3. CamScanner", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 0), 4)

        # Stitch & Save
        triplet = np.hstack([rectified_bgr, ai_bgr, ref_bgr])
        out_path = os.path.join(args.out_dir, f"triplet_baseline_{rec.original_name}")
        cv2.imwrite(out_path, triplet, [cv2.IMWRITE_JPEG_QUALITY, 100])
        count += 1
    
    print(f"\\n✅ Saved {count} Baseline Triplets to: {args.out_dir}")

if __name__ == "__main__":
    main()