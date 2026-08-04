"""
real_annotations.py
--------------------
Parses a Roboflow COCO **polygon** export (per the TA's instruction: use the
polygon tool, not keypoint) and turns it into clean, consistently-ordered
4-corner labels for the real photo evaluation set (Section 1.2 / 2.1-2.2).

Why canonicalization is needed:
    Roboflow stores each polygon's vertices in whatever order they were
    clicked. Manually checking this project's 14-photo export showed all
    polygons share the same winding direction, but 2 of the 14 (12.jpg,
    14.jpg) started from a different corner than the other 12. Rather than
    re-labeling in Roboflow, we canonicalize programmatically: enforce one
    winding direction, then rotate every polygon's point list so it always
    starts at the vertex nearest the image's top-left, in the same
    TL -> TR -> BR -> BL order the synthetic pipeline already uses
    (synth_dataset.py / random_perspective_corners).

IMPORTANT: this heuristic (start at min(x+y)) works well for photos that
aren't rotated more than roughly +/-45 degrees from upright. Always eyeball
the visualization this module produces (see visualize_all()) before trusting
it blindly -- that's exactly the Section 1.2/4.4-style check the assignment
keeps emphasizing.
"""
from __future__ import annotations
import os
import json
import cv2
import numpy as np
from dataclasses import dataclass


@dataclass
class RealPhotoAnnotation:
    file_name: str          # Roboflow's renamed file, matches what's on disk
    original_name: str       # your original filename, from the "extra" field
    width: int
    height: int
    corners_px: np.ndarray   # (4,2) float32, canonical TL,TR,BR,BL order, pixel coords
    corners_norm: np.ndarray  # (4,2) float32, same order, normalized to [0,1]


def _signed_area(pts: np.ndarray) -> float:
    s = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return s / 2


def canonicalize_corners(pts: list | np.ndarray) -> np.ndarray:
    """
    Take 4 (x,y) points in ANY order/winding and return them in a fixed
    TL, TR, BR, BL convention, robust to whichever corner Roboflow's export
    happened to start from.
    """
    pts = np.array(pts, dtype=np.float32)
    assert pts.shape == (4, 2), f"expected 4 points, got {pts.shape}"

    # 1. Enforce one consistent winding direction (this dataset's polygons
    #    are all counter-clockwise in image coords -- i.e. negative signed
    #    area -- flip if a photo's polygon came out the other way).
    if _signed_area(pts) > 0:
        pts = pts[::-1].copy()

    # 2. Rotate so index 0 = point nearest the top-left (min x + y).
    start = int(np.argmin(pts.sum(axis=1)))
    pts = np.roll(pts, -start, axis=0)
    # After this roll (given the CCW winding), order is TL, BL, BR, TR.

    # 3. Reverse to standard clockwise TL, TR, BR, BL, matching
    #    synth_dataset.py's convention exactly.
    pts = np.array([pts[0], pts[3], pts[2], pts[1]], dtype=np.float32)
    return pts


def load_roboflow_coco(json_path: str) -> list[RealPhotoAnnotation]:
    """
    Parses a Roboflow COCO polygon export. Assumes exactly one polygon per
    image (one document per photo). Raises if an image has 0 or >1
    annotations, since that needs a human decision, not a silent guess.
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    images_by_id = {im["id"]: im for im in data["images"]}
    anns_by_image: dict[int, list] = {}
    for ann in data["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    records = []
    for img_id, img in images_by_id.items():
        anns = anns_by_image.get(img_id, [])
        if len(anns) != 1:
            raise ValueError(
                f"Image '{img['file_name']}' has {len(anns)} annotations, expected "
                f"exactly 1. Fix this in Roboflow before re-exporting."
            )
        seg = anns[0]["segmentation"][0]
        pts = [(seg[i], seg[i + 1]) for i in range(0, len(seg), 2)]
        if len(pts) == 5 and pts[0] == pts[-1]:
            pts = pts[:4]  # drop the closing repeated point Roboflow adds
        if len(pts) != 4:
            raise ValueError(
                f"Image '{img['file_name']}' polygon has {len(pts)} points "
                f"(after dedup), expected 4. Was it drawn as a proper quad?"
            )

        w, h = img["width"], img["height"]
        corners_px = canonicalize_corners(pts)
        corners_norm = corners_px / np.array([w, h], dtype=np.float32)

        records.append(RealPhotoAnnotation(
            file_name=img["file_name"],
            original_name=img.get("extra", {}).get("name", img["file_name"]),
            width=w, height=h,
            corners_px=corners_px,
            corners_norm=corners_norm,
        ))

    records.sort(key=lambda r: r.original_name)
    return records


def visualize_all(records: list[RealPhotoAnnotation], images_dir: str, out_dir: str):
    """
    Draws the 4 canonical corners on every real photo.
    Updated to automatically find either your original high-res names or Roboflow's long names!
    """
    os.makedirs(out_dir, exist_ok=True)
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255)]  # TL,TR,BR,BL (BGR: Blue, Green, Red, Yellow)
    labels = ["TL", "TR", "BR", "BL"]

    for rec in records:
        # First, try to load your original clean filename (e.g., '1.jpg')
        img_path = os.path.join(images_dir, rec.original_name)
        img = cv2.imread(img_path)
        
        # If that fails, fallback to Roboflow's long name
        if img is None:
            img_path = os.path.join(images_dir, rec.file_name)
            img = cv2.imread(img_path)
            
        if img is None:
            print(f"  [skip] could not read {rec.original_name} or {rec.file_name}")
            continue

        h, w = img.shape[:2]
        # Since these are high-res images, scale the coordinates to draw them in the right spot!
        corners_scale = rec.corners_norm * np.array([w, h], dtype=np.float32)

        for i, (pt, color, label) in enumerate(zip(corners_scale, colors, labels)):
            p = tuple(pt.astype(int))
            cv2.circle(img, p, int(max(h, w) * 0.01), color, -1) # Dynamic circle size for high-res
            cv2.putText(img, label, (p[0] + 10, p[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, max(h, w) * 0.001, color, 3)
        pts_poly = corners_scale.astype(int).reshape(-1, 1, 2)
        cv2.polylines(img, [pts_poly], True, (200, 200, 200), 2)

        out_path = os.path.join(out_dir, f"check_{rec.original_name}")
        cv2.imwrite(out_path, img)

    print(f"\nSuccessfully wrote {len(records)} annotated check images to {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    # Adjust these paths to match where you put your Roboflow export
    JSON_PATH = "../data/annotations/_annotations.coco.json"
    IMAGES_DIR = "../data/real_photos"
    OUT_DIR = "../outputs/corner_check"

    records = load_roboflow_coco(JSON_PATH)
    print(f"Parsed {len(records)} annotated real photos.")
    for r in records:
        print(f"  {r.original_name}: corners_norm={r.corners_norm.tolist()}")

    visualize_all(records, IMAGES_DIR, OUT_DIR)
