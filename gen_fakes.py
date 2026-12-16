"""Generate the fake-image sets used by FQ-Det (Study 2).

A generator family = the 10 trained generators of one Study 1 arm (runs_ln/<arm>_s<seed>/G.pt, LayerNorm runs).
For every family, each of its 10 generators produces 2,400 training and 600 test images with fixed, disjoint
noise seeds, giving fakes/fakes_train_<family>.npy (24,000 images) and fakes/fakes_test_<family>.npy (6,000 images),
uint8, 128x128x3. fqdet/extract.py reads these files.

Usage:
    python gen_fakes.py                  # uses runs_ln/, writes fakes/ (finished files are skipped)
"""
import argparse
import os

import numpy as np
import torch

from evaluate import generate
from models import Generator
from train import Z_DIM

FAMILIES = ("classical", "bottleneck", "matched", "hqcgan")
N_GEN_SEEDS = 10
TRAIN_PER_G, TEST_PER_G = 2400, 600
TRAIN_NOISE, TEST_NOISE = 31000000, 41000000


def load_G(arm, seed, runs, dev):
    G = Generator(Z_DIM).to(dev)
    G.load_state_dict(torch.load(os.path.join(runs, f"{arm}_s{seed}", "G.pt"), map_location=dev))
    return G.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_ln")
    ap.add_argument("--out", default="fakes")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    for fi, fam in enumerate(FAMILIES):
        for split, per, base in (("train", TRAIN_PER_G, TRAIN_NOISE), ("test", TEST_PER_G, TEST_NOISE)):
            path = os.path.join(a.out, f"fakes_{split}_{fam}.npy")
            if os.path.exists(path):
                continue
            arr = np.concatenate([generate(load_G(fam, s, a.runs, dev), per, base + 100 * fi + s, dev)
                                  for s in range(N_GEN_SEEDS)])
            np.save(path, arr)
            print(f"{path}: {arr.shape}", flush=True)


if __name__ == "__main__":
    main()
