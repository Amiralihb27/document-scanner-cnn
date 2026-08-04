"""
dataset.py
----------
Implements Section 2.2 ("Wrap the synthetic generator in a Dataset") and
2.3 ("Split by source scan... freeze validation and test sets").

Key design points, straight from the assignment:
  - TRAIN split: __getitem__ generates a fresh (input, target, corners)
    sample every call -> effectively infinite training data.
  - VAL/TEST splits: __getitem__ uses a seed derived from the index, and
    caches the result -> every epoch, and every model you compare, sees the
    exact same images.
  - Splitting happens at the SCAN level (which files go to train/val/test),
    never at the generated-sample level, so the same source document can't
    leak across splits.

This file has a soft dependency on torch: if torch isn't installed yet,
SyntheticDocDataset still works as a plain indexable object (useful for
`test_dataset.py` below), and will slot into a real torch.utils.data.DataLoader
once torch is available in your venv.
"""

from __future__ import annotations
import os
import glob
import numpy as np
import cv2

try:
    from torch.utils.data import Dataset
except ImportError:  # allows this file to be imported/tested before `pip install torch`
    class Dataset:  # minimal stand-in with the same interface
        pass

from synth_dataset import generate_synthetic_sample


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

# Working resolution cap for loaded scans/backgrounds. The final training
# resolution is only ~256-512px, so processing at full phone-camera
# resolution (often 10+ MP) wastes enormous time on every degradation step
# (especially the illumination-gradient Gaussian blur) for zero visual
# benefit downstream. 1600px on the longer side is comfortably more detail
# than a 512px output needs.
MAX_WORKING_DIM = 1000


def _load_capped(path: str, max_dim: int = MAX_WORKING_DIM) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest > max_dim:
        scale = max_dim / longest
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def list_images(folder: str) -> list[str]:
    """All image files directly inside `folder`, sorted for reproducibility."""
    files = []
    for ext in IMAGE_EXTS:
        files.extend(glob.glob(os.path.join(folder, f"*{ext}")))
        files.extend(glob.glob(os.path.join(folder, f"*{ext.upper()}")))
    files = sorted(set(files))
    if not files:
        raise FileNotFoundError(
            f"No images found in '{folder}'. Did you add your files there yet?"
        )
    return files


def split_scans(scan_paths: list[str], val_frac: float = 0.1, test_frac: float = 0.1,
                 seed: int = 0) -> tuple[list[str], list[str], list[str]]:
    """
    Section 2.3: split the SOURCE SCANS (not generated samples) 80/10/10 by
    default. Deterministic given `seed`, so re-running this always gives the
    same split.
    """
    rng = np.random.default_rng(seed)
    idx = np.arange(len(scan_paths))
    rng.shuffle(idx)

    n = len(idx)
    n_test = max(1, int(round(n * test_frac))) if n >= 3 else 0
    n_val = max(1, int(round(n * val_frac))) if n >= 3 else 0

    test_idx = idx[:n_test]
    val_idx = idx[n_test:n_test + n_val]
    train_idx = idx[n_test + n_val:]

    if len(train_idx) == 0:
        raise ValueError(
            f"Only {n} scans provided -- not enough for a train/val/test split. "
            f"Add more scans, or reduce val_frac/test_frac."
        )

    train = [scan_paths[i] for i in train_idx]
    val = [scan_paths[i] for i in val_idx]
    test = [scan_paths[i] for i in test_idx]
    return train, val, test


class SyntheticDocDataset(Dataset):
    """
    One dataset class serves both mandatory tasks: each item carries the
    enhancement (input, target) pair AND the corner-detector (input, labels)
    pair, generated from the exact same synthetic sample so nothing has to
    be regenerated or re-aligned downstream.
    """

    def __init__(self, scan_paths: list[str], background_paths: list[str],
                 split: str, rectified_size: tuple[int, int] = (512, 512),
                 corner_input_size: tuple[int, int] = (384, 384),
                 samples_per_epoch: int | None = None,
                 val_test_size: int = 200, seed: int = 0):
        assert split in ("train", "val", "test")
        if split == "train" and not samples_per_epoch:
            raise ValueError("train split requires samples_per_epoch (Section 3.2's "
                              "'effective dataset size per epoch' option)")

        self.scan_paths = scan_paths
        self.background_paths = background_paths
        self.split = split
        self.rectified_size = rectified_size
        # Corner detector needs a FIXED input size for batching, even though
        # background photos vary in size. corners_norm is already in [0,1],
        # so resizing here doesn't invalidate the labels -- normalized
        # coordinates are resolution-independent by construction (Section 2.2).
        self.corner_input_size = corner_input_size
        self.seed = seed
        self.length = samples_per_epoch if split == "train" else val_test_size
        self._cache: dict[int, dict] = {}  # frozen val/test samples live here

    def __len__(self) -> int:
        return self.length

    @staticmethod
    def _load(path: str) -> np.ndarray:
        return _load_capped(path)

    def __getitem__(self, idx: int) -> dict:
        if self.split != "train" and idx in self._cache:
            return self._cache[idx]

        if self.split == "train":
            rng = np.random.default_rng()  # fresh randomness every call
        else:
            # Deterministic per-index seed -> same sample every epoch/run
            rng = np.random.default_rng(self.seed * 1_000_003 + idx)

        scan_path = self.scan_paths[rng.integers(0, len(self.scan_paths))]
        bg_path = self.background_paths[rng.integers(0, len(self.background_paths))]
        scan = self._load(scan_path)
        background = self._load(bg_path)

        sample = generate_synthetic_sample(scan, background, rng,
                                            rectified_size=self.rectified_size)

        # [0,1] normalize, HWC -> CHW (matches what PyTorch expects)
        def to_chw01(img: np.ndarray) -> np.ndarray:
            return np.transpose(img.astype(np.float32) / 255.0, (2, 0, 1))

        raw_resized = cv2.resize(sample.raw_composited, self.corner_input_size,
                                  interpolation=cv2.INTER_AREA)

        item = {
            # Enhancement network (Section 3): rectified degraded crop -> clean scan
            "enhance_input": to_chw01(sample.rectified_input),
            "enhance_target": to_chw01(sample.clean_target),
            # Corner detector (Section 5): raw simulated photo -> 4 normalized corners
            "corner_input": to_chw01(raw_resized),
            "corners_norm": sample.corners_norm.astype(np.float32).reshape(-1),  # (8,)
            "scan_path": scan_path,
        }

        if self.split != "train":
            self._cache[idx] = item
        return item


def build_datasets(scans_dir: str, backgrounds_dir: str,
                    rectified_size=(512, 512), samples_per_epoch=2000,
                    val_test_size=200, split_seed=0):
    """Convenience one-call setup: list files, split, build all three Datasets."""
    scan_paths = list_images(scans_dir)
    background_paths = list_images(backgrounds_dir)

    train_scans, val_scans, test_scans = split_scans(scan_paths, seed=split_seed)
    print(f"Scans -> train: {len(train_scans)}, val: {len(val_scans)}, test: {len(test_scans)} "
          f"(total {len(scan_paths)}); backgrounds available: {len(background_paths)}")

    train_ds = SyntheticDocDataset(train_scans, background_paths, "train",
                                    rectified_size, samples_per_epoch=samples_per_epoch,
                                    seed=split_seed)
    val_ds = SyntheticDocDataset(val_scans, background_paths, "val",
                                  rectified_size, val_test_size=val_test_size,
                                  seed=split_seed)
    test_ds = SyntheticDocDataset(test_scans, background_paths, "test",
                                   rectified_size, val_test_size=val_test_size,
                                   seed=split_seed)
    return train_ds, val_ds, test_ds


def build_frozen_eval_dataset(scan_paths: list[str], background_paths: list[str],
                               rectified_size=(256, 256), size: int = 100, seed: int = 999):
    """
    Section 3.3 needs a PSNR/SSIM number for the TRAINING split too, but the
    normal train Dataset regenerates fresh samples forever (by design, for
    training) so there's nothing fixed to score. This builds a frozen,
    seeded evaluation subset drawn from `scan_paths` (pass in train_ds's own
    scan list to get a "how well did it fit what it saw" number) using the
    exact same frozen-sampling mechanism as the val/test splits internally
    -- just under a distinct seed so it doesn't collide with the real val/test.
    """
    return SyntheticDocDataset(scan_paths, background_paths, split="val",
                                rectified_size=rectified_size, val_test_size=size, seed=seed)


class PreloadedDocDataset(Dataset):
    """Reads pre-generated .npz files instantly from disk. Bypasses the CPU bottleneck."""
    def __init__(self, pool_dir: str, split: str):
        self.split_dir = os.path.join(pool_dir, split)
        if not os.path.exists(self.split_dir):
            raise FileNotFoundError(f"Could not find pre-generated data at {self.split_dir}. Run pregenerate.py first!")
        
        self.files = sorted(glob.glob(os.path.join(self.split_dir, "*.npz")))
        if not self.files:
            raise FileNotFoundError(f"No .npz files found in {self.split_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        # Load the pre-processed numpy array (takes milliseconds)
        data = np.load(self.files[idx])
        return {
            "enhance_input": data["enhance_input"],
            "enhance_target": data["enhance_target"],
            "corner_input": data["corner_input"],
            "corners_norm": data["corners_norm"]
        }

def build_preloaded_datasets(pool_dir: str):
    """Returns train, val, test datasets using the fast preloaded method."""
    print(f"Loading ultra-fast pre-generated datasets from {pool_dir}...")
    train_ds = PreloadedDocDataset(pool_dir, "train")
    val_ds = PreloadedDocDataset(pool_dir, "val")
    test_ds = PreloadedDocDataset(pool_dir, "test")
    return train_ds, val_ds, test_ds