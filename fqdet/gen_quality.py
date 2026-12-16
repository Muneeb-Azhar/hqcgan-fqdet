"""EXPLORATORY (added after peer review): quality of every Study 1 generator in DINOv2 feature space.

FD-DINOv2 (Frechet distance of DINOv2-L CLS features; Stein et al., NeurIPS 2023) and KID (polynomial-kernel MMD,
unbiased; Binkowski et al., ICLR 2018) between each generator's 3,000 fakes (2,400 train + 600 test images from
gen_fakes.py) and CelebA-HQ real images. Lower = closer to real faces. Uses the cached 128-px features
(columns 768: are DINOv2). Writes gen_quality.csv (one row per generator) and prints the per-arm summary.
"""
import os

import numpy as np
import pandas as pd
from scipy import linalg

HERE = os.path.dirname(os.path.abspath(__file__))
FAMS = ("classical", "bottleneck", "matched", "hqcgan")
TRAIN_PER_G, TEST_PER_G = 2400, 600


def feats(name):
    return np.load(os.path.join(HERE, "feats", "128", f"{name}.npy"))[:, 768:].astype(np.float64)


def fd(a, b):
    m1, m2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs, _ = linalg.sqrtm(s1 @ s2, disp=False)
    return float(((m1 - m2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs.real))


def kid(a, b, subsets=50, size=1000, seed=0):
    rng = np.random.default_rng(seed)
    d = a.shape[1]
    vals = []
    for _ in range(subsets):
        x, y = a[rng.choice(len(a), size, replace=False)], b[rng.choice(len(b), size, replace=False)]
        kxx, kyy, kxy = (x @ x.T / d + 1) ** 3, (y @ y.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3
        m = size
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                    - 2 * kxy.mean())
    return float(np.mean(vals))


def main():
    real = np.concatenate([feats("train_real"), feats("test_real")])
    rows = []
    # reference: two disjoint halves of the real images (floor of the metric at this sample size)
    rng = np.random.default_rng(0)
    p = rng.permutation(len(real))
    rows.append({"arm": "real_vs_real", "seed": -1, "fd_dinov2": fd(real[p[:3000]], real[p[3000:]]),
                 "kid": kid(real[p[:3000]], real[p[3000:]])})
    for fam in FAMS:
        tr, te = feats(f"train_fake_{fam}"), feats(f"test_fake_{fam}")
        for s in range(10):
            x = np.concatenate([tr[s * TRAIN_PER_G:(s + 1) * TRAIN_PER_G], te[s * TEST_PER_G:(s + 1) * TEST_PER_G]])
            rows.append({"arm": fam, "seed": s, "fd_dinov2": fd(x, real), "kid": kid(x, real)})
            print(fam, s, round(rows[-1]["fd_dinov2"], 1), round(rows[-1]["kid"], 4), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "gen_quality.csv"), index=False)
    print(df.groupby("arm")[["fd_dinov2", "kid"]].agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
