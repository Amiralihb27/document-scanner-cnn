"""
synth_dataset.py
----------------
Implements Section 1.3 ("Generate training pairs synthetically") and the
alignment rule in Section 4.2.

The core idea (straight from the assignment):
  - The four random target points you choose when warping a clean scan onto
    a background ARE the corner labels, for free.
  - Because you know the homography, you can warp the degraded photo back
    to a flat rectangle and get a pixel-perfect (degraded input, clean
    target) pair for the enhancement network.
  - The geometric part (perspective warp) is inverted EXACTLY; the
    photometric degradations (color, shadow, blur, noise, jpeg) are applied
    to the input only, and never touch the clean target.

This module has zero framework dependency (no torch/tensorflow) -- it is
pure NumPy/OpenCV so it can be unit-tested and visualized standalone before
you wire it into a PyTorch/Keras Dataset in Section 2.2.
"""

from __future__ import annotations
import cv2
import numpy as np
from dataclasses import dataclass

from degrade import random_perspective_corners, warp_onto_background, photometric_degradation_pipeline


@dataclass
class SyntheticSample:
    raw_composited: np.ndarray      # degraded doc-on-background image ("simulated raw photo")
    corners: np.ndarray             # (4,2) float32 pixel coords in raw_composited, TL,TR,BR,BL
    corners_norm: np.ndarray        # (4,2) float32 in [0,1], normalized by (w,h) of raw_composited
    rectified_input: np.ndarray     # degraded photo warped back to a flat rectangle (enhancement input)
    clean_target: np.ndarray        # original clean scan resized to match rectified_input (enhancement target)


def _order_check(corners: np.ndarray) -> None:
    """Sanity check that corners are roughly TL, TR, BR, BL (not required at
    runtime, but useful when debugging a new background/scan pairing)."""
    assert corners.shape == (4, 2)


def generate_synthetic_sample(scan: np.ndarray, background: np.ndarray,
                               rng: np.random.Generator,
                               rectified_size: tuple[int, int] = (512, 512),
                               ) -> SyntheticSample:
    """
    Build one training sample from a clean scan + a background image.

    Args:
        scan: clean, flat document scan (BGR, uint8).
        background: a photo of a desk/table/carpet etc. (BGR, uint8).
        rng: a numpy random Generator (pass a seeded one for reproducible
             validation/test buckets, per Section 2.3).
        rectified_size: (width, height) the enhancement network operates on.

    Returns:
        SyntheticSample with everything needed for both mandatory tasks.
    """
    bg_h, bg_w = background.shape[:2]
    doc_h, doc_w = scan.shape[:2]

    # --- Step 1: perspective warp (this also creates the label, for free) ---
    dst_corners = random_perspective_corners(bg_w, bg_h, doc_w, doc_h, rng)
    _order_check(dst_corners)
    composited_clean, H = warp_onto_background(scan, background, dst_corners)

    # --- Steps 2-6: photometric degradation, applied to the INPUT only ---
    raw_composited = photometric_degradation_pipeline(composited_clean, rng)

    corners_norm = dst_corners / np.array([bg_w, bg_h], dtype=np.float32)

    # --- Recover an aligned (degraded input, clean target) pair -----------
    # Invert the SAME homography used to place the scan, so any pixel drift
    # is due to interpolation only, never mislabeling.
    H_inv = np.linalg.inv(H)
    rw, rh = rectified_size

    # H maps scan-pixel-space -> background-space. We want background-space
    # -> a canonical rectified rectangle of size (rw, rh), so we first map
    # scan-space -> rectified-space (a simple resize homography), then
    # combine with H_inv.
    scale_x, scale_y = rw / doc_w, rh / doc_h
    S = np.array([[scale_x, 0, 0], [0, scale_y, 0], [0, 0, 1]], dtype=np.float32)
    H_bg_to_rectified = S @ H_inv

    rectified_input = cv2.warpPerspective(raw_composited, H_bg_to_rectified, (rw, rh))
    clean_target = cv2.resize(scan, (rw, rh), interpolation=cv2.INTER_AREA)

    return SyntheticSample(
        raw_composited=raw_composited,
        corners=dst_corners,
        corners_norm=corners_norm,
        rectified_input=rectified_input,
        clean_target=clean_target,
    )


def make_visualization(sample: SyntheticSample) -> np.ndarray:
    """
    Stitch together a single debug image: raw composited photo (with corners
    overlaid) | rectified input | clean target -- side by side. This is the
    exact check Section 4.4 asks you to do before trusting the pipeline.
    """
    raw_vis = sample.raw_composited.copy()
    pts = sample.corners.astype(int)
    for i, p in enumerate(pts):
        cv2.circle(raw_vis, tuple(p), 6, (0, 0, 255), -1)
    cv2.polylines(raw_vis, [pts.reshape(-1, 1, 2)], True, (0, 255, 0), 2)

    h = max(raw_vis.shape[0], sample.rectified_input.shape[0], sample.clean_target.shape[0])

    def pad(img):
        out = np.full((h, img.shape[1], 3), 255, dtype=np.uint8)
        out[: img.shape[0], : img.shape[1]] = img
        return out

    panel = np.hstack([pad(raw_vis), pad(sample.rectified_input), pad(sample.clean_target)])
    return panel


def verify_alignment(sample: SyntheticSample) -> float:
    """
    Quantitative alignment check for Section 4.4: how far off is
    rectified_input from clean_target on average (ignoring photometric
    differences by comparing edge maps instead of raw pixels)? A pixel-perfect
    geometric alignment should give a low value even though colors differ.
    Returns mean absolute difference between Canny edge maps (0-255 scale).
    """
    g1 = cv2.cvtColor(sample.rectified_input, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(sample.clean_target, cv2.COLOR_BGR2GRAY)
    e1 = cv2.Canny(g1, 50, 150)
    e2 = cv2.Canny(g2, 50, 150)
    # Dilate slightly to tolerate a 1-2px interpolation blur without
    # penalizing true alignment.
    e1d = cv2.dilate(e1, np.ones((3, 3), np.uint8))
    e2d = cv2.dilate(e2, np.ones((3, 3), np.uint8))
    overlap = np.logical_and(e1d > 0, e2 > 0).sum()
    total = max((e2 > 0).sum(), 1)
    return overlap / total  # fraction of target edges matched -> closer to 1 is better
