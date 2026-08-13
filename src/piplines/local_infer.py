"""
local_infer.py
--------------
Standalone local inference script for Task 1 Document Enhancement.
Runs locally on CPU or GPU without Google Colab dependencies.

Usage (Single Image):
    python local_infer.py --ckpt ./enhance_dropout_p005.pt --input ./my_document.jpg

Usage (Folder of Images):
    python local_infer.py --ckpt ./enhance_dropout_p005.pt --input ./my_images_folder
"""

import os
import argparse
import cv2
import numpy as np
import torch
import torch.nn as nn

# ==============================================================================
# Self-Contained U-Net Definition for Local Portability
# ==============================================================================
class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))

class Up(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch // 2 + skip_ch, out_ch)
    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)

class EnhancementUNet(nn.Module):
    def __init__(self, base_channels: int = 32, depth: int = 4, use_dropout: bool = False):
        super().__init__()
        c = base_channels
        channels = [c * (2 ** i) for i in range(depth + 1)]

        self.in_conv = DoubleConv(3, channels[0])
        self.downs = nn.ModuleList([Down(channels[i], channels[i + 1]) for i in range(depth)])
        self.dropout = nn.Dropout2d(p=0.05) if use_dropout else nn.Identity()
        self.ups = nn.ModuleList([Up(channels[i + 1], channels[i], channels[i]) for i in reversed(range(depth))])
        self.out_conv = nn.Conv2d(channels[0], 3, kernel_size=1)
        self.out_act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = [self.in_conv(x)]
        for down in self.downs:
            skips.append(down(skips[-1]))

        x = skips[-1]
        x = self.dropout(x)

        for i, up in enumerate(self.ups):
            skip = skips[-(i + 2)]
            x = up(x, skip)

        return self.out_act(self.out_conv(x))

# ==============================================================================
# Helper Functions
# ==============================================================================
def imread_exif_correct(path: str) -> np.ndarray | None:
    """Loads an image and auto-corrects orientation from smartphone EXIF metadata."""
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

def process_file(model, img_path, device, out_dir, infer_size=1024):
    raw_img = imread_exif_correct(img_path)
    if raw_img is None:
        print(f"❌ Failed to load: {img_path}")
        return

    filename = os.path.basename(img_path)
    
    # Resize to square input size
    resized_bgr = cv2.resize(raw_img, (infer_size, infer_size), interpolation=cv2.INTER_AREA)

    # Convert BGR -> RGB [0, 1] Tensor
    rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
    tensor_in = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))
    tensor_in = torch.from_numpy(tensor_in).unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        tensor_out = model(tensor_in)

    # Convert back to OpenCV BGR
    pred_rgb = tensor_out.squeeze(0).cpu().numpy()
    pred_rgb = np.transpose(pred_rgb, (1, 2, 0))
    ai_bgr = cv2.cvtColor(np.clip(pred_rgb * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

    # Save outputs locally
    os.makedirs(out_dir, exist_ok=True)
    enhanced_path = os.path.join(out_dir, f"enhanced_{filename}")
    side_by_side_path = os.path.join(out_dir, f"comparison_{filename}")

    # 1. Save pure enhanced image
    cv2.imwrite(enhanced_path, ai_bgr, [cv2.IMWRITE_JPEG_QUALITY, 100])

    # 2. Save side-by-side comparison
    cv2.putText(resized_bgr, "Input", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
    cv2.putText(ai_bgr, "Enhanced AI", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 4)
    side_by_side = np.hstack([resized_bgr, ai_bgr])
    cv2.imwrite(side_by_side_path, side_by_side, [cv2.IMWRITE_JPEG_QUALITY, 100])

    print(f"✅ Successfully Enhanced: {filename} -> Saved in {out_dir}")

def main():
    parser = argparse.ArgumentParser(description="Local Task 1 Document Enhancement Inference")
    parser.add_argument("--ckpt", required=True, help="Path to local .pt model checkpoint")
    parser.add_argument("--input", required=True, help="Path to single image OR directory of images")
    parser.add_argument("--out-dir", default="./local_outputs", help="Directory to save enhanced results")
    parser.add_argument("--infer-size", type=int, default=1024, help="Resolution for inference (e.g. 1024)")
    args = parser.parse_args()

    # Hardware detection (Uses GPU if available, else CPU)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🖥️ Running locally on device: {device.upper()}")

    # Load Checkpoint
    print(f"Loading checkpoint: {args.ckpt}")
    checkpoint = torch.load(args.ckpt, map_location=device)

    ckpt_args = checkpoint.get("args", {})
    base_channels = ckpt_args.get("base_channels", 32) if isinstance(ckpt_args, dict) else 32
    depth = ckpt_args.get("depth", 4) if isinstance(ckpt_args, dict) else 4

    model = EnhancementUNet(base_channels=base_channels, depth=depth, use_dropout=False).to(device)
    model.load_state_dict(checkpoint.get("model_state", checkpoint))
    model.eval()

    # Check if input is a single file or a directory
    if os.path.isfile(args.input):
        process_file(model, args.input, device, args.out_dir, args.infer_size)
    elif os.path.isdir(args.input):
        valid_exts = (".jpg", ".jpeg", ".png", ".bmp")
        files = [os.path.join(args.input, f) for f in os.listdir(args.input) if f.lower().endswith(valid_exts)]
        print(f"Found {len(files)} images in folder: {args.input}")
        for f in files:
            process_file(model, f, device, args.out_dir, args.infer_size)
    else:
        print(f"❌ Invalid input path: {args.input}")

if __name__ == "__main__":
    main()