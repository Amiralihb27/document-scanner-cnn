%cd /content/docscanner/src
# Task 1 Pipeline - Full Image Batch Enhancement (Whole Folder)

from google.colab import drive
import os, cv2, torch
import numpy as np
import matplotlib.pyplot as plt
from model_enhance import EnhancementUNet

# 1. Mount Drive & Set Directory
drive.mount('/content/drive', force_remount=False)
os.chdir('/content/docscanner/src')

# --- CONFIGURATION ---
INPUT_DIR = "/content/drive/MyDrive/TA_CV_Images"
OUTPUT_DIR = "/content/drive/MyDrive/TA_CV_Images_Enhanced"
MODEL_PATH = "/content/drive/MyDrive/enhance_dropout_p005.pt"
# ---------------------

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

os.makedirs(OUTPUT_DIR, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

# 2. Load Model
print(f"Loading best enhancement model from: {MODEL_PATH}")
ckpt = torch.load(MODEL_PATH, map_location=device)
ckpt_args = ckpt.get("args", {})
base_ch = ckpt_args.get("base_channels", 32) if isinstance(ckpt_args, dict) else 32
depth = ckpt_args.get("depth", 4) if isinstance(ckpt_args, dict) else 4

model = EnhancementUNet(base_channels=base_ch, depth=depth, use_dropout=False).to(device)
model.load_state_dict(ckpt.get("model_state", ckpt))
model.eval()

# 3. Process all images in TA_CV_Images
valid_exts = (".jpg", ".jpeg", ".png", ".bmp")
files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(valid_exts)]

if not files:
    print(f"❌ No images found in {INPUT_DIR}")
else:
    print(f"Found {len(files)} images. Enhancing full images in batch...\n")

    for filename in files:
        img_path = os.path.join(INPUT_DIR, filename)
        raw_img = imread_exif_correct(img_path)
        if raw_img is None: continue

        # Resize whole uncropped image to square for U-Net
        img_resized = cv2.resize(raw_img, (1024, 1024), interpolation=cv2.INTER_AREA)

        # Convert to Tensor
        tensor_in = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        tensor_in = np.transpose(tensor_in.astype(np.float32) / 255.0, (2, 0, 1))
        tensor_in = torch.from_numpy(tensor_in).unsqueeze(0).to(device)

        # AI Inference
        with torch.no_grad():
            tensor_out = model(tensor_in)

        pred_rgb = tensor_out.squeeze(0).cpu().numpy()
        pred_rgb = np.transpose(pred_rgb, (1, 2, 0))
        ai_bgr = cv2.cvtColor(np.clip(pred_rgb * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

        # Stitch & Save Output
        comparison = np.hstack([img_resized, ai_bgr])
        out_path = os.path.join(OUTPUT_DIR, f"enhanced_full_{filename}")
        cv2.imwrite(out_path, comparison, [cv2.IMWRITE_JPEG_QUALITY, 100])
        print(f"  ✅ Saved: {out_path}")

    print(f"\n🎉 Finished batch processing! Enhanced outputs saved to Drive:\n👉 {OUTPUT_DIR}")