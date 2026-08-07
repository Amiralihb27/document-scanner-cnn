"""
pregenerate.py
--------------
Runs the slow CPU degradation pipeline ONCE and saves the results to disk.
This turns 4-minute epochs into 10-second epochs.
"""
import os
import argparse
import numpy as np
from tqdm import tqdm

from dataset import build_datasets

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scans-dir", default="../data/scans")
    p.add_argument("--backgrounds-dir", default="../data/backgrounds")
    p.add_argument("--out-dir", default="../data/pool", help="Where to save the fast dataset")
    p.add_argument("--rectified-size", type=int, default=256)
    p.add_argument("--train-samples", type=int, default=2000)
    p.add_argument("--val-test-size", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()

def save_split(dataset, split_name, out_dir):
    split_dir = os.path.join(out_dir, split_name)
    os.makedirs(split_dir, exist_ok=True)
    
    print(f"Pre-generating {len(dataset)} samples for {split_name}...")
    for i in tqdm(range(len(dataset))):
        item = dataset[i] # This runs the slow CPU generation
        
        # Save as a compressed numpy file (loads instantly during training)
        out_path = os.path.join(split_dir, f"sample_{i:04d}.npz")
        np.savez_compressed(
            out_path,
            enhance_input=item["enhance_input"],
            enhance_target=item["enhance_target"],
            corner_input=item["corner_input"],
            corners_norm=item["corners_norm"]
        )

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    
    # 1. Load the slow live-generation datasets
    train_ds, val_ds, test_ds = build_datasets(
        args.scans_dir, args.backgrounds_dir,
        rectified_size=(args.rectified_size, args.rectified_size),
        samples_per_epoch=args.train_samples,
        val_test_size=args.val_test_size,
        split_seed=args.seed
    )
    
    # 2. Generate and save them permanently to disk
    save_split(val_ds, "val", args.out_dir)
    save_split(test_ds, "test", args.out_dir)
    save_split(train_ds, "train", args.out_dir)
    
    print(f"Done! Fast dataset saved to {os.path.abspath(args.out_dir)}")

if __name__ == "__main__":
    main()