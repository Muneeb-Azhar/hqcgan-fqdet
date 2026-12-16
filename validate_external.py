"""Validation checks for the external zero-shot result (all 40 runs).

 1. Loader control : CelebA-HQ test reals and DCGAN pool fakes are written to PNG folders and read back
                     with evaluate.load_folder (the external code path). AUC must equal the in-memory AUC.
 2. JPEG control   : the same CelebA-HQ reals and DCGAN fakes are passed through the external set's
                     format (upsample to 256, JPEG quality 95 with 4:2:0 chroma subsampling -- the same
                     quantisation table the external files use -- then bicubic back to 128).
                     If AUC stays high, JPEG/format shift does not explain the external failure.
 3. Label control  : swapping real/fake folders must give exactly 1 - AUC.

Usage: python validate_external.py --runs runs_ln --n 2000
Writes external_validation.csv.
"""
import argparse
import io
import json
import os
import shutil
import tempfile

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from evaluate import list_runs, load_folder, scores
from models import Discriminator


def auc(sr, sf):
    return roc_auc_score(np.r_[np.ones(len(sr)), np.zeros(len(sf))], np.r_[sr, sf])


def jpeg_like_external(arr):
    out = np.empty_like(arr)
    for i, x in enumerate(arr):
        im = Image.fromarray(x).resize((256, 256), Image.BICUBIC)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=95, subsampling=2)  # 2 = 4:2:0, as in the external files
        out[i] = np.asarray(Image.open(buf).convert("RGB").resize((128, 128), Image.BICUBIC))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_ln")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    real = np.load(os.path.join(a.data_dir, "test_real.npy"))[: a.n]
    fake = np.load(os.path.join(a.runs, "shared_fake_pool.npy"))[: a.n]

    tmp = tempfile.mkdtemp()
    for name, arr in (("real", real), ("fake", fake)):
        os.makedirs(os.path.join(tmp, name))
        for i, x in enumerate(arr):
            Image.fromarray(x).save(os.path.join(tmp, name, f"{i:05d}.png"))
    real_f, fake_f = load_folder(os.path.join(tmp, "real")), load_folder(os.path.join(tmp, "fake"))
    shutil.rmtree(tmp)
    print("loader round-trip identical pixels:", np.array_equal(real_f, real) and np.array_equal(fake_f, fake))

    real_j, fake_j = jpeg_like_external(real), jpeg_like_external(fake)
    ext_r, ext_f = load_folder("external_data/real", limit=a.n), load_folder("external_data/fake", limit=a.n)

    rows = []
    for arm, seed, d in list_runs(a.runs):
        hn = json.load(open(os.path.join(d, "log.json")))["args"].get("head_norm", "none")
        D = Discriminator(arm, head_norm=hn).to(dev)
        D.load_state_dict(torch.load(os.path.join(d, "D.pt"), map_location=dev))
        D.eval()
        s = lambda x: scores(D, x, dev)
        sr, sf = s(real), s(fake)
        er, ef = s(ext_r), s(ext_f)
        rows.append({"arm": arm, "seed": seed,
                     "auc_in_memory": auc(sr, sf),
                     "auc_via_loader": auc(s(real_f), s(fake_f)),
                     "auc_jpeg_pipeline": auc(s(real_j), s(fake_j)),
                     "auc_external": auc(er, ef),
                     "auc_external_swapped": auc(ef, er)})
    df = pd.DataFrame(rows)
    df.to_csv("external_validation.csv", index=False)
    print(df.drop(columns="seed").groupby("arm").mean().round(4))
    print("max |loader - in-memory|:", (df.auc_via_loader - df.auc_in_memory).abs().max())
    print("max |swapped - (1 - ext)|:", (df.auc_external_swapped - (1 - df.auc_external)).abs().max())


if __name__ == "__main__":
    main()
