"""
Quick smoke test for degrade.py + synth_dataset.py using procedurally
generated dummy images (so it runs with zero external data). Once you drop
real scans into data/scans/ and backgrounds into data/backgrounds/, swap the
dummy generators below for cv2.imread(...) calls.
"""
import os
import sys
import numpy as np
import cv2

sys.path.insert(0, ".")
from synth_dataset import generate_synthetic_sample, make_visualization, verify_alignment


def make_dummy_scan(w=900, h=1200) -> np.ndarray:
    """A fake 'clean scan': white page with black text-like bars and a box."""
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    rng = np.random.default_rng(0)
    y = 60
    while y < h - 100:
        bar_w = rng.integers(int(w * 0.3), int(w * 0.85))
        cv2.rectangle(img, (60, y), (60 + bar_w, y + 18), (30, 30, 30), -1)
        y += rng.integers(30, 55)
    cv2.rectangle(img, (int(w * 0.55), int(h * 0.65)), (int(w * 0.85), int(h * 0.85)), (80, 80, 80), 2)
    return img


def make_dummy_background(w=1400, h=1050) -> np.ndarray:
    """A fake wood-desk-like background: brownish noisy gradient."""
    rng = np.random.default_rng(1)
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[..., 0] = 60   # B
    base[..., 1] = 100  # G
    base[..., 2] = 140  # R
    grain = rng.normal(0, 12, size=(h, w, 1)).astype(np.float32)
    base += grain
    return np.clip(base, 0, 255).astype(np.uint8)


def main():
    scan = make_dummy_scan()
    background = make_dummy_background()

    rng = np.random.default_rng(42)
    sample = generate_synthetic_sample(scan, background, rng, rectified_size=(512, 683))

    print("raw_composited:", sample.raw_composited.shape)
    print("corners (px):\n", sample.corners)
    print("corners (norm):\n", sample.corners_norm)
    print("rectified_input:", sample.rectified_input.shape)
    print("clean_target:", sample.clean_target.shape)

    score = verify_alignment(sample)
    print(f"alignment score (edge overlap fraction, higher=better): {score:.3f}")

    panel = make_visualization(sample)
    out_dir = "../outputs"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "pipeline_check.png")
    ok = cv2.imwrite(out_path, panel)
    if ok:
        print("Wrote visualization to", os.path.abspath(out_path))
    else:
        print("FAILED to write visualization to", os.path.abspath(out_path))


if __name__ == "__main__":
    main()
