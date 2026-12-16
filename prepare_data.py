"""Download CelebA-HQ 256x256 (korexyz/celeba-hq-256x256 on Hugging Face, as in the paper),
resize to 128x128, and save a fixed 80/20 split as uint8 arrays.

The paper does not publish its split, so we fix our own (split seed 42) and keep it
identical for every model and every training seed. Only training randomness varies.

Usage:
    python prepare_data.py --out data
"""
import argparse
import os

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--test-frac", type=float, default=0.2)
    args = ap.parse_args()

    from datasets import load_dataset, concatenate_datasets

    ds = load_dataset("korexyz/celeba-hq-256x256")
    full = concatenate_datasets([ds[s] for s in ds.keys()])  # train 28k + validation 2k = 30k
    n = len(full)
    print(f"Loaded {n} images")

    arr = np.empty((n, args.size, args.size, 3), dtype=np.uint8)
    for i, ex in enumerate(full):
        img = ex["image"].convert("RGB").resize((args.size, args.size), Image.BICUBIC)
        arr[i] = np.asarray(img)
        if (i + 1) % 5000 == 0:
            print(f"  resized {i + 1}/{n}")

    rng = np.random.default_rng(args.split_seed)
    idx = rng.permutation(n)
    n_test = int(round(n * args.test_frac))
    test_idx, train_idx = np.sort(idx[:n_test]), np.sort(idx[n_test:])

    os.makedirs(args.out, exist_ok=True)
    np.save(os.path.join(args.out, "train_real.npy"), arr[train_idx])
    np.save(os.path.join(args.out, "test_real.npy"), arr[test_idx])
    np.save(os.path.join(args.out, "split_indices.npy"), {"train": train_idx, "test": test_idx}, allow_pickle=True)
    print(f"Saved train={len(train_idx)} test={len(test_idx)} to {args.out}/")


if __name__ == "__main__":
    main()
