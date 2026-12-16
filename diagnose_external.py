"""Diagnose the external zero-shot result: where do FFHQ reals and StyleGAN fakes fall relative to
CelebA-HQ reals and DCGAN fakes? Prints mean D(x) per image source for every run, plus AUCs of
CelebA-HQ real vs FFHQ real (pure domain shift, no fakes involved).

Usage: python diagnose_external.py --runs runs_ln --n 2000
Writes external_diagnosis.csv and external_montage.png.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from evaluate import list_runs, load_folder, scores
from models import Discriminator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_ln")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    src = {
        "celeba_real": np.load(os.path.join(a.data_dir, "test_real.npy"))[: a.n],
        "dcgan_fake_pool": np.load(os.path.join(a.runs, "shared_fake_pool.npy"))[: a.n],
        "ffhq_real": load_folder("external_data/real", limit=a.n),
        "stylegan_fake": load_folder("external_data/fake", limit=a.n),
    }
    rows = []
    for arm, seed, d in list_runs(a.runs):
        hn = json.load(open(os.path.join(d, "log.json")))["args"].get("head_norm", "none")
        D = Discriminator(arm, head_norm=hn).to(dev)
        D.load_state_dict(torch.load(os.path.join(d, "D.pt"), map_location=dev))
        D.eval()
        s = {k: scores(D, v, dev) for k, v in src.items()}
        r = {"arm": arm, "seed": seed, **{f"mean_{k}": v.mean() for k, v in s.items()}}
        y2 = lambda p, q: roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(q))], np.r_[p, q])
        r["auc_celeba_real_vs_ffhq_real"] = y2(s["celeba_real"], s["ffhq_real"])
        r["auc_celeba_real_vs_stylegan"] = y2(s["celeba_real"], s["stylegan_fake"])
        r["auc_ffhq_real_vs_stylegan"] = y2(s["ffhq_real"], s["stylegan_fake"])
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv("external_diagnosis.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.drop(columns="seed").groupby("arm").mean().round(3).T)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 8, figsize=(8, 4.4))
    for i, k in enumerate(src):
        for j in range(8):
            ax[i, j].imshow(src[k][j * 50])
            ax[i, j].axis("off")
        ax[i, 0].set_title(k, fontsize=7, loc="left")
    fig.tight_layout()
    fig.savefig("external_montage.png", dpi=110)


if __name__ == "__main__":
    main()
