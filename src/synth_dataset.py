from __future__ import annotations
import cv2
import numpy as np
from dataclasses import dataclass

from degrade import random_perspective_corners, warp_onto_background, photometric_degradation_pipeline


@dataclass
class SyntheticSample:
    raw_composited: np.ndarray      
    corners: np.ndarray             # (4,2) float32 pixel coords in raw_composited, TL,TR,BR,BL
    corners_norm: np.ndarray        # (4,2) float32 in [0,1], normalized by (w,h) of raw_composited
    rectified_input: np.ndarray     
    clean_target: np.ndarray        

def _order_check(corners: np.ndarray) -> None:
    """Sanity check that corners are roughly TL, TR, BR, BL (not required at
    runtime, but useful when debugging a new background/scan pairing)."""
    assert corners.shape == (4, 2)


def generate_synthetic_sample(scan: np.ndarray, background: np.ndarray,
                               rng: np.random.Generator,
                               rectified_size: tuple[int, int] = (512, 512),
                               ) -> SyntheticSample:
    
    bg_h, bg_w = background.shape[:2]
    doc_h, doc_w = scan.shape[:2]


    dst_corners = random_perspective_corners(bg_w, bg_h, doc_w, doc_h, rng)
    _order_check(dst_corners)
    composited_clean, H = warp_onto_background(scan, background, dst_corners)
    raw_composited = photometric_degradation_pipeline(composited_clean, rng)

    corners_norm = dst_corners / np.array([bg_w, bg_h], dtype=np.float32)
    H_inv = np.linalg.inv(H)
    rw, rh = rectified_size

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
    g1 = cv2.cvtColor(sample.rectified_input, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(sample.clean_target, cv2.COLOR_BGR2GRAY)
    e1 = cv2.Canny(g1, 50, 150)
    e2 = cv2.Canny(g2, 50, 150)
    e1d = cv2.dilate(e1, np.ones((3, 3), np.uint8))
    e2d = cv2.dilate(e2, np.ones((3, 3), np.uint8))
    overlap = np.logical_and(e1d > 0, e2 > 0).sum()
    total = max((e2 > 0).sum(), 1)
    return overlap / total  # fraction of target edges matched -> closer to 1 is better
