"""Evaluate every finished run under three protocols.

  own           : real test images vs fakes from the run's OWN generator (what the paper did).
                  Caveat: each arm is tested on a different fake set, so a weaker generator
                  makes its discriminator look better.
  shared_all    : real test images vs ONE common fake pool drawn equally from every trained
                  generator (all arms, all seeds). Every discriminator sees identical images.
  shared_others : the same pool with the run's own generator's fakes removed, i.e. only
                  fakes from generators this discriminator never trained against.
  external      : optional zero-shot test on folders you supply (e.g. FFHQ reals vs
                  StyleGAN2-ADA fakes). No fine-tuning.

Usage:
    python evaluate.py --runs runs --data-dir data
    python evaluate.py --runs runs --data-dir data --ext-real ffhq_dir --ext-fake sg2ada_dir

Writes results.csv (one row per run x protocol).
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

from models import Discriminator, Generator
from train import Z_DIM, to_float

EVAL_NOISE_SEED = 20251117


def list_runs(runs_dir):
    out = []
    for d in sorted(glob.glob(os.path.join(runs_dir, "*_s*"))):
        if os.path.exists(os.path.join(d, "D.pt")):
            arm, seed = os.path.basename(d).rsplit("_s", 1)
            out.append((arm, int(seed), d))
    return out


@torch.no_grad()
def generate(G, n, seed, dev, batch=256):
    g = torch.Generator(device=dev).manual_seed(seed)
    imgs = []
    for i in range(0, n, batch):
        z = torch.randn(min(batch, n - i), Z_DIM, device=dev, generator=g)
        x = G(z)
        imgs.append(((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu())
    return torch.cat(imgs).numpy()


@torch.no_grad()
def scores(D, imgs_u8, dev, batch=256):
    out = []
    for i in range(0, len(imgs_u8), batch):
        x = to_float(torch.from_numpy(imgs_u8[i:i + batch]).to(dev))
        out.append(torch.sigmoid(D(x)).cpu())
    return torch.cat(out).numpy()


def metrics(s_real, s_fake):
    y = np.r_[np.ones(len(s_real)), np.zeros(len(s_fake))]  # 1 = real
    s = np.r_[s_real, s_fake]
    pred = (s >= 0.5).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return {"n_real": len(s_real), "n_fake": len(s_fake), "acc": accuracy_score(y, pred), "auc": roc_auc_score(y, s),
            "prec_macro": p, "rec_macro": r, "f1_macro": f,
            "rec_real": float((pred[y == 1] == 1).mean()), "rec_fake": float((pred[y == 0] == 0).mean())}


def load_folder(path, size=128, limit=0):
    from PIL import Image

    files = sorted(f for f in glob.glob(os.path.join(path, "**", "*"), recursive=True)
                   if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")))
    if limit:
        files = files[:limit]
    arr = np.empty((len(files), size, size, 3), dtype=np.uint8)
    for i, f in enumerate(files):
        arr[i] = np.asarray(Image.open(f).convert("RGB").resize((size, size), Image.BICUBIC))
    return arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--ext-real", default="")
    ap.add_argument("--ext-fake", default="")
    ap.add_argument("--ext-limit", type=int, default=0)
    ap.add_argument("--q-backend", default="torch", choices=["torch", "pennylane"])
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real_test = np.load(os.path.join(args.data_dir, "test_real.npy"))
    n_test = len(real_test)
    runs = list_runs(args.runs)
    if not runs:
        raise SystemExit(f"No finished runs in {args.runs}/")
    print(f"{len(runs)} finished runs, {n_test} real test images")

    def load_G(d):
        G = Generator(Z_DIM).to(dev)
        G.load_state_dict(torch.load(os.path.join(d, "G.pt"), map_location=dev))
        return G.eval()

    # 1) shared pool: an equal share from every trained generator
    #    (own-generator fakes are made later, one run at a time, to keep memory low)
    per_gen = int(np.ceil(n_test / len(runs)))
    pool, pool_src = [], []
    for k, (arm, seed, d) in enumerate(runs):
        pool.append(generate(load_G(d), per_gen, EVAL_NOISE_SEED + 1000 + k, dev))
        pool_src += [d] * per_gen
    pool = np.concatenate(pool)
    pool_src = np.array(pool_src)
    keep = np.random.default_rng(EVAL_NOISE_SEED).permutation(len(pool))[:n_test]
    pool, pool_src = pool[keep], pool_src[keep]
    np.save(os.path.join(args.runs, "shared_fake_pool.npy"), pool)

    ext_real = load_folder(args.ext_real, limit=args.ext_limit) if args.ext_real else None
    ext_fake = load_folder(args.ext_fake, limit=args.ext_limit) if args.ext_fake else None

    rows = []
    for arm, seed, d in runs:
        with open(os.path.join(d, "log.json")) as f:
            head_norm = json.load(f)["args"].get("head_norm", "none")
        D = Discriminator(arm, args.q_backend, head_norm=head_norm).to(dev)
        D.load_state_dict(torch.load(os.path.join(d, "D.pt"), map_location=dev))
        D.eval()
        s_real = scores(D, real_test, dev)
        s_pool = scores(D, pool, dev)
        s_own = scores(D, generate(load_G(d), n_test, EVAL_NOISE_SEED + seed, dev), dev)
        np.savez(os.path.join(d, "scores.npz"), real=s_real, own=s_own, pool=s_pool, pool_is_own=pool_src == d)
        res = {
            "own": metrics(s_real, s_own),
            "shared_all": metrics(s_real, s_pool),
            "shared_others": metrics(s_real, s_pool[pool_src != d]),
        }
        if ext_real is not None and ext_fake is not None:
            res["external"] = metrics(scores(D, ext_real, dev), scores(D, ext_fake, dev))
        for proto, m in res.items():
            rows.append({"arm": arm, "seed": seed, "protocol": proto, **m})
        print(f"{arm:10s} s{seed}: " + "  ".join(f"{p} AUC {m['auc']:.4f} acc {m['acc']:.4f}" for p, m in res.items()))

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
