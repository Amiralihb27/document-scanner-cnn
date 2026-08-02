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
    Draws the 4 canonical corners (numbered 0=TL,1=TR,2=BR,3=BL, each a
    different color) on every real photo, so you can eyeball whether the
    canonicalization actually landed on the right corners consistently --
    exactly the manual check Section 1.2's hint insists on.
    """
    os.makedirs(out_dir, exist_ok=True)
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255)]  # TL,TR,BR,BL
    labels = ["TL", "TR", "BR", "BL"]

    for rec in records:
        img_path = os.path.join(images_dir, rec.file_name)
        img = cv2.imread(img_path)
        if img is None:
            print(f"  [skip] could not read {img_path}")
            continue

        for i, (pt, color, label) in enumerate(zip(rec.corners_px, colors, labels)):
            p = tuple(pt.astype(int))
            cv2.circle(img, p, 8, color, -1)
            cv2.putText(img, label, (p[0] + 10, p[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        pts_poly = rec.corners_px.astype(int).reshape(-1, 1, 2)
        cv2.polylines(img, [pts_poly], True, (200, 200, 200), 1)

        out_path = os.path.join(out_dir, f"check_{rec.original_name}")
        cv2.imwrite(out_path, img)

    print(f"Wrote {len(records)} annotated check images to {os.path.abspath(out_dir)}")
    print("Open them and confirm: TL (blue) is always the same physical corner of the "
          "page across all photos, TR (green) likewise, etc. If any photo looks wrong, "
          "tell me which one -- we can special-case it rather than redo the labeling.")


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
