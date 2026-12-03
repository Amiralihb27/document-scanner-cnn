from __future__ import annotations
import os
import json
import cv2
import numpy as np
from dataclasses import dataclass


@dataclass
class RealPhotoAnnotation:
    file_name: str          
    original_name: str       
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
    pts = np.array(pts, dtype=np.float32)
    assert pts.shape == (4, 2), f"expected 4 points, got {pts.shape}"

    if _signed_area(pts) > 0:
        pts = pts[::-1].copy()

    start = int(np.argmin(pts.sum(axis=1)))
    pts = np.roll(pts, -start, axis=0)
   
    pts = np.array([pts[0], pts[3], pts[2], pts[1]], dtype=np.float32)
    return pts


def load_roboflow_coco(json_path: str) -> list[RealPhotoAnnotation]:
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
    os.makedirs(out_dir, exist_ok=True)
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255)]  # TL,TR,BR,BL (BGR: Blue, Green, Red, Yellow)
    labels = ["TL", "TR", "BR", "BL"]

    for rec in records:
        img_path = os.path.join(images_dir, rec.original_name)
        img = cv2.imread(img_path)
        
        if img is None:
            img_path = os.path.join(images_dir, rec.file_name)
            img = cv2.imread(img_path)
            
        if img is None:
            print(f"  [skip] could not read {rec.original_name} or {rec.file_name}")
            continue

        h, w = img.shape[:2]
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
    JSON_PATH = "../data/annotations/_annotations.coco.json"
    IMAGES_DIR = "../data/real_photos"
    OUT_DIR = "../outputs/corner_check"

    records = load_roboflow_coco(JSON_PATH)
    print(f"Parsed {len(records)} annotated real photos.")
    for r in records:
        print(f"  {r.original_name}: corners_norm={r.corners_norm.tolist()}")

    visualize_all(records, IMAGES_DIR, OUT_DIR)
