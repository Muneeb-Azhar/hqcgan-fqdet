"""Unpack the external zero-shot test set into real/ and fake/ image folders.

Source: test split of "140k Real and Fake Faces" (Hugging Face: TheKernel01/140k-Real-and-Fake-Faces),
        real = FFHQ (NVIDIA), fake = StyleGAN ("1 Million Fake Faces"). 256x256 JPEG.
The original JPEG bytes are written unchanged (no re-encoding); evaluate.py resizes to 128x128 with
the same bicubic filter used for CelebA-HQ in prepare_data.py.

Usage:
    python prepare_external.py --raw external_data/raw --out external_data
    python evaluate.py --runs runs_ln --ext-real external_data/real --ext-fake external_data/fake
"""
import argparse
import glob
import os

import pyarrow.parquet as pq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="external_data/raw")
    ap.add_argument("--out", default="external_data")
    args = ap.parse_args()

    dirs = {0: os.path.join(args.out, "real"), 1: os.path.join(args.out, "fake")}  # dataset labels: 0 real, 1 fake
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    counts = {0: 0, 1: 0}
    for f in sorted(glob.glob(os.path.join(args.raw, "test-*.parquet"))):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=1000, columns=["image", "label"]):
            for row in batch.to_pylist():
                lab = row["label"]
                with open(os.path.join(dirs[lab], f"{counts[lab]:05d}.jpg"), "wb") as fh:
                    fh.write(row["image"]["bytes"])
                counts[lab] += 1
    print(f"real: {counts[0]}  fake: {counts[1]}  -> {args.out}")


if __name__ == "__main__":
    main()
