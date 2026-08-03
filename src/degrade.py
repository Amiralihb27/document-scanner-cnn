"""
degrade.py
----------
Implements Section 4 ("Enhance the Dataset with Realistic Degradations") of the
assignment. Every function here is pure OpenCV / NumPy -- no third-party
augmentation libraries, as required by the assignment's implementation note.

Each degradation is a standalone, randomized function so you can:
  - call them individually while debugging,
  - chain them in `degrade_pipeline()` for training,
  - and easily add a new degradation later (submission criteria explicitly
    asks you to be ready to do this).

All functions operate on uint8 BGR images (OpenCV convention) unless noted.
"""

from __future__ import annotations
import cv2
import numpy as np


# --------------------------------------------------------------------------
# 1. Perspective warp (also used to generate corner labels -- see synth_dataset.py)
# --------------------------------------------------------------------------

def random_perspective_corners(bg_w: int, bg_h: int, doc_w: int, doc_h: int,
                                rng: np.random.Generator,
                                min_scale: float = 0.5, max_scale: float = 0.95,
                                max_rotation_deg: float = 20.0,
                                max_shear: float = 0.08) -> np.ndarray:
    """
    Produce four random target points (TL, TR, BR, BL order) inside a
    background of size (bg_w, bg_h), representing where the document's
    corners will land after warping. This directly gives you the corner
    labels for free (Section 1.3 / 4.1).

    Returns an array of shape (4, 2), dtype float32, order:
        [top-left, top-right, bottom-right, bottom-left]
    """
    scale = rng.uniform(min_scale, max_scale)
    w = doc_w * scale
    h = doc_h * scale

    # Base rectangle centered at origin
    base = np.array([
        [-w / 2, -h / 2],
        [ w / 2, -h / 2],
        [ w / 2,  h / 2],
        [-w / 2,  h / 2],
    ], dtype=np.float32)

    # Random rotation
    theta = np.deg2rad(rng.uniform(-max_rotation_deg, max_rotation_deg))
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]], dtype=np.float32)

    # Random shear (approximates the "never perfectly overhead" perspective look
    # when combined with per-corner jitter below)
    shx = rng.uniform(-max_shear, max_shear)
    shy = rng.uniform(-max_shear, max_shear)
    Sh = np.array([[1, shx], [shy, 1]], dtype=np.float32)

    pts = base @ (R @ Sh).T

    # Independent per-corner jitter -> genuine (non-affine) perspective distortion
    jitter_scale = 0.06 * max(w, h)
    pts += rng.normal(0, jitter_scale, size=pts.shape).astype(np.float32)

    # Random center placement, keeping the quad safely inside the background
    margin = 0.05
    cx_range = (bg_w * margin + w / 2, bg_w * (1 - margin) - w / 2)
    cy_range = (bg_h * margin + h / 2, bg_h * (1 - margin) - h / 2)
    cx = rng.uniform(min(cx_range), max(cx_range)) if cx_range[0] < cx_range[1] else bg_w / 2
    cy = rng.uniform(min(cy_range), max(cy_range)) if cy_range[0] < cy_range[1] else bg_h / 2

    pts[:, 0] += cx
    pts[:, 1] += cy

    # Clip to stay inside the background canvas
    pts[:, 0] = np.clip(pts[:, 0], 0, bg_w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, bg_h - 1)

    return pts.astype(np.float32)


def warp_onto_background(scan: np.ndarray, background: np.ndarray,
                          dst_corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Warp `scan` (the clean document image) onto `background` using the
    homography that sends the scan's own four corners to `dst_corners`.

    Returns:
        composited: the background with the warped scan pasted onto it (uint8)
        H: the 3x3 homography (scan -> background) used, so it can be inverted
           later to recover a pixel-perfect (degraded input, clean target) pair.
    """
    h, w = scan.shape[:2]
    src_corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
                            dtype=np.float32)
    H = cv2.getPerspectiveTransform(src_corners, dst_corners.astype(np.float32))

    bg_h, bg_w = background.shape[:2]
    warped_scan = cv2.warpPerspective(scan, H, (bg_w, bg_h))
    mask = cv2.warpPerspective(np.ones((h, w), dtype=np.uint8) * 255, H, (bg_w, bg_h))
    mask3 = cv2.merge([mask, mask, mask]) if background.ndim == 3 else mask
    mask_bool = mask3 > 0

    composited = background.copy()
    composited[mask_bool] = warped_scan[mask_bool]
    return composited, H


# --------------------------------------------------------------------------
# 2. Scaling / resolution loss
# --------------------------------------------------------------------------

def degrade_resolution(img: np.ndarray, rng: np.random.Generator,
                        min_factor: float = 2.0, max_factor: float = 4.0) -> np.ndarray:
    """Downscale then upscale back, simulating distance / sensor resolution loss."""
    factor = rng.uniform(min_factor, max_factor)
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, int(w / factor)), max(1, int(h / factor))),
                        interpolation=cv2.INTER_AREA)
    back = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return back


# --------------------------------------------------------------------------
# 3. Brightness, contrast, color cast
# --------------------------------------------------------------------------

def degrade_color(img: np.ndarray, rng: np.random.Generator,
                   brightness_range=(-40, 40), contrast_range=(0.7, 1.3),
                   cast_range=(0.9, 1.1)) -> np.ndarray:
    """Random brightness/contrast, plus a warm/cool color cast on R and B channels."""
    out = img.astype(np.float32)

    contrast = rng.uniform(*contrast_range)
    brightness = rng.uniform(*brightness_range)
    out = out * contrast + brightness

    # BGR order: index 0 = B, index 2 = R
    b_cast = rng.uniform(*cast_range)
    r_cast = rng.uniform(*cast_range)
    out[..., 0] *= b_cast
    out[..., 2] *= r_cast

    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# 4. Illumination gradients and shadows
# --------------------------------------------------------------------------

def _smooth_random_field(h: int, w: int, rng: np.random.Generator,
                          low_res: int = 8, blur_frac: float = 0.3,
                          max_kernel: int = 151) -> np.ndarray:
    """Generate a smooth random scalar field in [0, 1] of size (h, w)."""
    small = rng.uniform(0, 1, size=(low_res, low_res)).astype(np.float32)
    field = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    # Cap kernel size: the field is already low-frequency (upsampled from a
    # tiny low_res grid), so a huge kernel adds cost without adding realism.
    k = min(max(3, int(blur_frac * min(h, w)) | 1), max_kernel)
    field = cv2.GaussianBlur(field, (k, k), 0)
    field -= field.min()
    if field.max() > 1e-6:
        field /= field.max()
    return field


def degrade_illumination(img: np.ndarray, rng: np.random.Generator,
                          gradient_strength=(0.5, 1.0),
                          n_shadows=(0, 3),
                          shadow_strength=(0.3, 0.7)) -> np.ndarray:
    """
    Multiply the image by a smooth random illumination gradient, then
    composite soft, blurred random-polygon shadows at reduced intensity.
    """
    h, w = img.shape[:2]
    out = img.astype(np.float32)

    # Global gradient: map field from [gradient_strength_low, 1.0]
    lo = rng.uniform(*gradient_strength)
    field = _smooth_random_field(h, w, rng, low_res=6, blur_frac=0.6)
    gradient = lo + (1 - lo) * field
    out *= gradient[..., None]

    # Soft shadow polygons
    n = rng.integers(n_shadows[0], n_shadows[1] + 1)
    shadow_mask = np.ones((h, w), dtype=np.float32)
    for _ in range(n):
        n_pts = rng.integers(3, 7)
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        radius = rng.uniform(0.2, 0.6) * max(h, w)
        angles = np.sort(rng.uniform(0, 2 * np.pi, n_pts))
        radii = radius * rng.uniform(0.5, 1.0, n_pts)
        pts = np.stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)], axis=1)
        pts = pts.astype(np.int32)

        poly = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(poly, [pts], 255)
        k = min(max(3, int(0.15 * max(h, w)) | 1), 151)
        poly = cv2.GaussianBlur(poly, (k, k), 0).astype(np.float32) / 255.0

        strength = rng.uniform(*shadow_strength)
        shadow_mask *= (1 - poly * strength)

    out *= shadow_mask[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# 5. Blur and noise
# --------------------------------------------------------------------------

def degrade_blur_noise(img: np.ndarray, rng: np.random.Generator,
                        blur_kernel_range=(1, 5), noise_std_range=(2, 10),
                        motion_blur_prob: float = 0.3) -> np.ndarray:
    """Gaussian or slight motion blur (camera shake), followed by Gaussian noise."""
    out = img.copy()

    if rng.uniform() < motion_blur_prob:
        ksize = int(rng.integers(*blur_kernel_range) * 2 + 3)
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        angle = rng.uniform(0, 180)
        kernel[ksize // 2, :] = 1.0
        M = cv2.getRotationMatrix2D((ksize / 2, ksize / 2), angle, 1.0)
        kernel = cv2.warpAffine(kernel, M, (ksize, ksize))
        kernel /= max(kernel.sum(), 1e-6)
        out = cv2.filter2D(out, -1, kernel)
    else:
        k = int(rng.integers(*blur_kernel_range) * 2 + 1)
        out = cv2.GaussianBlur(out, (k, k), 0)

    std = rng.uniform(*noise_std_range)
    noise = rng.normal(0, std, size=out.shape).astype(np.float32)
    out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


# --------------------------------------------------------------------------
# 6. JPEG compression
# --------------------------------------------------------------------------

def degrade_jpeg(img: np.ndarray, rng: np.random.Generator,
                  quality_range=(30, 80)) -> np.ndarray:
    """Re-encode at a random JPEG quality and decode back."""
    quality = int(rng.integers(*quality_range))
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return img
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


# --------------------------------------------------------------------------
# Full photometric pipeline (steps 2-6 of Section 4.3; step 1 -- the warp --
# is handled separately in synth_dataset.py because it needs to touch the
# clean target's alignment bookkeeping too)
# --------------------------------------------------------------------------

def photometric_degradation_pipeline(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Applies steps 2-6 from Section 4.3 in sequence, to the INPUT only.
    Never call this on the clean target.
    """
    out = degrade_resolution(img, rng)
    out = degrade_color(out, rng)
    out = degrade_illumination(out, rng)
    out = degrade_blur_noise(out, rng)
    out = degrade_jpeg(out, rng)
    return out
