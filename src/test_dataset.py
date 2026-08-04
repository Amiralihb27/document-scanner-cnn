"""
Smoke test for dataset.py. Creates a handful of temporary dummy scans and
backgrounds (so it runs without your real files), builds train/val/test
Datasets, and checks:
  - shapes/dtypes of a batch item
  - that val/test items are frozen (same index -> identical array, always)
  - that train items differ across calls (fresh randomness each time)
  - that no scan filename appears in more than one split

Once you're happy this passes, point it at your real data/scans and
data/backgrounds folders (see `if __name__` block at the bottom).
"""
import os
import shutil
import tempfile
import numpy as np
import cv2

from dataset import build_datasets, SyntheticDocDataset


def _make_dummy_scan(path, seed):
    rng = np.random.default_rng(seed)
    img = np.full((1000, 750, 3), 255, dtype=np.uint8)
    y = 50
    while y < 900:
        w = rng.integers(200, 650)
        cv2.rectangle(img, (50, y), (50 + w, y + 16), (30, 30, 30), -1)
        y += rng.integers(25, 45)
    cv2.imwrite(path, img)


def _make_dummy_background(path, seed):
    rng = np.random.default_rng(seed)
    img = np.clip(np.random.default_rng(seed).normal(100, 20, (900, 1200, 3)), 0, 255).astype(np.uint8)
    cv2.imwrite(path, img)


def run_smoke_test():
    tmp = tempfile.mkdtemp()
    scans_dir = os.path.join(tmp, "scans")
    bg_dir = os.path.join(tmp, "backgrounds")
    os.makedirs(scans_dir)
    os.makedirs(bg_dir)

    for i in range(6):
        _make_dummy_scan(os.path.join(scans_dir, f"scan_{i}.png"), seed=i)
    for i in range(3):
        _make_dummy_background(os.path.join(bg_dir, f"bg_{i}.png"), seed=100 + i)

    try:
        train_ds, val_ds, test_ds = build_datasets(
            scans_dir, bg_dir, rectified_size=(256, 256),
            samples_per_epoch=20, val_test_size=5, split_seed=0,
        )

        # 1. No overlap between splits
        train_names = {os.path.basename(p) for p in train_ds.scan_paths}
        val_names = {os.path.basename(p) for p in val_ds.scan_paths}
        test_names = {os.path.basename(p) for p in test_ds.scan_paths}
        assert not (train_names & val_names), "train/val overlap!"
        assert not (train_names & test_names), "train/test overlap!"
        assert not (val_names & test_names), "val/test overlap!"
        print("OK: no scan overlap between train/val/test")

        # 2. Item shapes
        item = train_ds[0]
        print("enhance_input:", item["enhance_input"].shape, item["enhance_input"].dtype)
        print("enhance_target:", item["enhance_target"].shape)
        print("corner_input:", item["corner_input"].shape)
        print("corners_norm:", item["corners_norm"].shape, item["corners_norm"])
        assert item["enhance_input"].shape == (3, 256, 256)
        assert item["corners_norm"].shape == (8,)
        print("OK: item shapes correct (CHW, normalized)")

        # 3. Val/test are frozen
        v1 = val_ds[0]["enhance_input"]
        v2 = val_ds[0]["enhance_input"]
        assert np.array_equal(v1, v2), "val split is not frozen!"
        print("OK: val split is frozen across repeated access")

        # 4. Train is NOT frozen (fresh sample each call)
        t1 = train_ds[0]["enhance_input"]
        t2 = train_ds[0]["enhance_input"]
        assert not np.array_equal(t1, t2), "train split should differ across calls!"
        print("OK: train split generates fresh samples each call")

        print("\nAll dataset.py smoke tests passed.")
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    run_smoke_test()

    # --- Once your real data is in place, swap to this instead: -----------
    # train_ds, val_ds, test_ds = build_datasets(
    #     "../data/scans", "../data/backgrounds",
    #     rectified_size=(512, 512), samples_per_epoch=2000, val_test_size=200,
    # )
