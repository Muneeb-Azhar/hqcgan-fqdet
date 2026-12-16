"""Train and test detector heads on cached features (PROTOCOL Sections 2, 5-7). Resumable: finished runs are skipped.

Usage examples:
  python run.py --size 128 --n 4 --heads Q C Qnoent LP            (main experiment)
  python run.py --size 128 --n 2 --heads Q C                      (qubit study; also 6, 8)
  python run.py --size 64  --n 4 --heads Q C LP                   (image-size study)
  python run.py --size 128 --n 4 --heads Q C LP --k 16 64 256 1024  (training-set-size study)
Appends one row per (config, seed, held-out family) to results_fqdet.csv.
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve

from heads import make_head, n_params

HERE = os.path.dirname(os.path.abspath(__file__))
FAMS = ("classical", "bottleneck", "matched", "hqcgan")
EPOCHS, LR, HALF = 20, 1e-3, 128
OUT = os.path.join(HERE, "results_fqdet.csv")
FIELDS = ["size", "n", "head", "k", "seed", "holdout", "params", "auc_unseen", "tpr1_unseen", "acc_unseen", "ece_unseen",
          "auc_ext", "tpr1_ext", "acc_ext", "ece_ext", "auc_ext_swapped", "train_loss", "val_loss", "val_auc",
          "out_sd_unseen", "seconds"]


def load(size, name):
    return torch.from_numpy(np.load(os.path.join(HERE, "feats", str(size), f"{name}.npy")).astype(np.float32))


def tpr_at(y, s, fpr_max=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= fpr_max].max())


def ece(y, p, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def metrics(prefix, s_real, s_fake):
    y = np.r_[np.zeros(len(s_real)), np.ones(len(s_fake))]  # 1 = fake
    s = np.r_[s_real, s_fake]
    return {f"auc_{prefix}": roc_auc_score(y, s), f"tpr1_{prefix}": tpr_at(y, s),
            f"acc_{prefix}": float(((s >= 0.5) == y).mean()), f"ece_{prefix}": ece(y, s)}


@torch.no_grad()
def predict(m, x, bs=8192):
    m.eval()
    return torch.cat([torch.sigmoid(m(x[i:i + bs])) for i in range(0, len(x), bs)]).cpu().numpy()


def run_one(F, head, n, k, seed, holdout, dev):
    rng = np.random.default_rng(seed * 1000 + FAMS.index(holdout))
    torch.manual_seed(seed)
    real = F["train_real"]
    fakes = torch.cat([F[f"train_fake_{f}"][rng.permutation(len(F[f"train_fake_{f}"]))[:8000]] for f in FAMS if f != holdout])
    pr, pf = rng.permutation(len(real)), rng.permutation(len(fakes))
    nv_r, nv_f = len(real) // 10, len(fakes) // 10
    tr_r, va_r, tr_f, va_f = real[pr[nv_r:]], real[pr[:nv_r]], fakes[pf[nv_f:]], fakes[pf[:nv_f]]
    steps_full = EPOCHS * (min(len(tr_r), len(tr_f)) // HALF)
    if k:  # training-set-size study: k per class, same number of gradient steps as full data
        tr_r, tr_f = tr_r[rng.permutation(len(tr_r))[:k]], tr_f[rng.permutation(len(tr_f))[:k]]
    mu, sd = torch.cat([tr_r, tr_f]).mean(0), torch.cat([tr_r, tr_f]).std(0) + 1e-6
    z = lambda x: ((x - mu) / sd).to(dev)
    tr_r, tr_f, va = z(tr_r), z(tr_f), z(torch.cat([va_r, va_f]))
    yva = torch.cat([torch.zeros(nv_r), torch.ones(nv_f)]).to(dev)

    m = make_head(head, tr_r.shape[1], n).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    bce = nn.BCEWithLogitsLoss()
    g = torch.Generator(device=dev).manual_seed(seed)
    b = min(HALF, len(tr_r))
    steps_per_epoch = max(1, min(len(tr_r), len(tr_f)) // b) if not k else max(1, steps_full // EPOCHS)
    t0, tl = time.time(), 0.0
    for ep in range(EPOCHS):
        m.train()
        ir = torch.randperm(len(tr_r), device=dev, generator=g)
        if_ = torch.randperm(len(tr_f), device=dev, generator=g)
        tl = 0.0
        for st in range(steps_per_epoch):
            if k:
                sr = torch.randint(len(tr_r), (b,), device=dev, generator=g)
                sf = torch.randint(len(tr_f), (b,), device=dev, generator=g)
            else:
                sr, sf = ir[st * b:(st + 1) * b], if_[st * b:(st + 1) * b]
            x = torch.cat([tr_r[sr], tr_f[sf]])
            y = torch.cat([torch.zeros(len(sr)), torch.ones(len(sf))]).to(dev)
            opt.zero_grad(set_to_none=True)
            loss = bce(m(x), y)
            loss.backward()
            opt.step()
            tl += loss.item()
        tl /= steps_per_epoch
    m.eval()
    with torch.no_grad():
        vl = bce(m(va), yva).item()
    pva = predict(m, va)
    res = {"train_loss": tl, "val_loss": vl, "val_auc": roc_auc_score(yva.cpu().numpy(), pva), "params": n_params(m)}
    sr, sf = predict(m, z(F["test_real"])), predict(m, z(F[f"test_fake_{holdout}"]))
    res.update(metrics("unseen", sr, sf))
    res["out_sd_unseen"] = float(np.r_[sr, sf].std())
    er, ef = predict(m, z(F["ext_real"])), predict(m, z(F["ext_fake"]))
    res.update(metrics("ext", er, ef))
    res["auc_ext_swapped"] = roc_auc_score(np.r_[np.ones(len(er)), np.zeros(len(ef))], np.r_[er, ef])
    res["seconds"] = round(time.time() - t0, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--heads", nargs="+", default=["Q", "C", "Qnoent", "LP"])
    ap.add_argument("--k", type=int, nargs="+", default=[0], help="0 = full data")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    a = ap.parse_args()
    dev = torch.device("cuda")
    names = ["train_real", "test_real", "ext_real", "ext_fake"] + [f"{s}_fake_{f}" for s in ("train", "test") for f in FAMS]
    F = {nm: load(a.size, nm) for nm in names}
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as f:
            for r in csv.DictReader(f):
                done.add((r["size"], r["n"], r["head"], r["k"], r["seed"], r["holdout"]))
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for k in a.k:
            for seed in a.seeds:  # seed-first so an interrupted run still has complete paired seeds
                for holdout in FAMS:
                    for head in a.heads:
                        n = a.n if head != "LP" else 0
                        key = tuple(map(str, (a.size, n, head, k, seed, holdout)))
                        if key in done:
                            continue
                        r = run_one(F, head, max(n, 1), k, seed, holdout, dev)
                        row = dict(zip(["size", "n", "head", "k", "seed", "holdout"], key), **r)
                        w.writerow(row)
                        f.flush()
                        done.add(key)
                        print(f"size {a.size} n {n} {head:6s} k {k:4d} s{seed} hold {holdout:10s} unseen {r['auc_unseen']:.4f} "
                              f"ext {r['auc_ext']:.4f} val {r['val_auc']:.4f} sd {r['out_sd_unseen']:.3f} {r['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
