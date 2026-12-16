"""EXPLORATORY analyses added after peer review (not part of the pre-registered protocol).

The pre-registered runs and results (run.py, results_fqdet.csv) are untouched. Everything here is written to
results_exploratory.csv and curves_exploratory.jsonl. Q and C at the pre-registered learning rate repeat the
pre-registered runs exactly (same seeds and data order), which doubles as a reproducibility check.

Experiments
  main     : full data, n = 4. Heads Q, C and two ablations of the shared front end:
               FL = front end (Linear d->n, LayerNorm, pi*tanh) + Linear(n->1), no circuit or cell
               BL = Linear(d->n) + Linear(n->1), no LayerNorm or tanh (plain linear bottleneck)
             Extra, non-saturating metrics: log-loss, Brier score, FPR at 99.9% TPR. Extra test set "xarch":
             CelebA-HQ test reals vs StyleGAN fakes (a generator of a different architecture).
  lowdata  : k = 16 and 64 images per class, heads Q and C, pre-registered learning rate, with per-epoch
             training loss, validation loss and AUC, training-set AUC and gradient norms.
  lrcheck  : k = 16, heads Q and C, learning rates 3e-4 and 1e-2, seeds 0-4.

Usage: python exploratory.py --exp main lowdata lrcheck     (resumable; finished runs are skipped)
"""
import argparse
import csv
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve

from heads import Front, make_head, n_params
from run import EPOCHS, FAMS, HALF, LR, ece, load, predict, tpr_at

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_exploratory.csv")
CURVES = os.path.join(HERE, "curves_exploratory.jsonl")
METRICS = ["auc", "tpr1", "acc", "ece", "logloss", "brier", "fpr999"]
SETS = ["unseen", "ext", "xarch"]
FIELDS = (["exp", "head", "n", "k", "lr", "seed", "holdout", "params"] + [f"{m}_{s}" for s in SETS for m in METRICS]
          + ["train_loss", "val_loss", "val_auc", "train_auc", "out_sd_unseen", "seconds"])


class FrontLinear(nn.Module):  # FL: shared front end, then readout; no circuit or cell
    def __init__(self, d, n):
        super().__init__()
        self.front, self.out = Front(d, n), nn.Linear(n, 1)

    def forward(self, f):
        return self.out(self.front(f)).squeeze(1)


class Bottleneck(nn.Module):  # BL: d -> n -> 1, linear, no LayerNorm or tanh
    def __init__(self, d, n):
        super().__init__()
        self.a, self.out = nn.Linear(d, n), nn.Linear(n, 1)

    def forward(self, f):
        return self.out(self.a(f)).squeeze(1)


def build(kind, d, n):
    if kind == "FL":
        return FrontLinear(d, n)
    if kind == "BL":
        return Bottleneck(d, n)
    return make_head(kind, d, n)


def cell_params(m):
    return [p for nm, p in m.named_parameters() if nm in ("theta", "phi", "u", "v")]


def fpr_at_tpr(y, s, tpr_min=0.999):
    fpr, tpr, _ = roc_curve(y, s)
    return float(fpr[tpr >= tpr_min].min())


def metrics(prefix, s_real, s_fake):
    y = np.r_[np.zeros(len(s_real)), np.ones(len(s_fake))]
    s = np.r_[s_real, s_fake].astype(np.float64)
    p = np.clip(s, 1e-7, 1 - 1e-7)
    return {f"auc_{prefix}": roc_auc_score(y, s), f"tpr1_{prefix}": tpr_at(y, s),
            f"acc_{prefix}": float(((s >= 0.5) == y).mean()), f"ece_{prefix}": ece(y, s),
            f"logloss_{prefix}": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
            f"brier_{prefix}": float(((s - y) ** 2).mean()), f"fpr999_{prefix}": fpr_at_tpr(y, s)}


def run_one(F, head, n, k, seed, holdout, lr, dev, log_curves):
    # data selection and order identical to run.run_one
    rng = np.random.default_rng(seed * 1000 + FAMS.index(holdout))
    torch.manual_seed(seed)
    real = F["train_real"]
    fakes = torch.cat([F[f"train_fake_{f}"][rng.permutation(len(F[f"train_fake_{f}"]))[:8000]] for f in FAMS if f != holdout])
    pr, pf = rng.permutation(len(real)), rng.permutation(len(fakes))
    nv_r, nv_f = len(real) // 10, len(fakes) // 10
    tr_r, va_r, tr_f, va_f = real[pr[nv_r:]], real[pr[:nv_r]], fakes[pf[nv_f:]], fakes[pf[:nv_f]]
    steps_full = EPOCHS * (min(len(tr_r), len(tr_f)) // HALF)
    if k:
        tr_r, tr_f = tr_r[rng.permutation(len(tr_r))[:k]], tr_f[rng.permutation(len(tr_f))[:k]]
    mu, sd = torch.cat([tr_r, tr_f]).mean(0), torch.cat([tr_r, tr_f]).std(0) + 1e-6
    z = lambda x: ((x - mu) / sd).to(dev)
    tr_r, tr_f, va = z(tr_r), z(tr_f), z(torch.cat([va_r, va_f]))
    yva = torch.cat([torch.zeros(nv_r), torch.ones(nv_f)]).to(dev)

    m = build(head, tr_r.shape[1], n).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()
    g = torch.Generator(device=dev).manual_seed(seed)
    b = min(HALF, len(tr_r))
    steps_per_epoch = max(1, min(len(tr_r), len(tr_f)) // b) if not k else max(1, steps_full // EPOCHS)
    curve = []
    t0, tl = time.time(), 0.0
    for ep in range(EPOCHS):
        m.train()
        ir = torch.randperm(len(tr_r), device=dev, generator=g)
        if_ = torch.randperm(len(tr_f), device=dev, generator=g)
        tl, gn_all, gn_cell = 0.0, 0.0, 0.0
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
            if log_curves:
                gn_all += math.sqrt(sum(float(p.grad.pow(2).sum()) for p in m.parameters() if p.grad is not None))
                cp = [p for p in cell_params(m) if p.grad is not None]
                gn_cell += math.sqrt(sum(float(p.grad.pow(2).sum()) for p in cp)) if cp else 0.0
            opt.step()
            tl += loss.item()
        tl /= steps_per_epoch
        if log_curves:
            m.eval()
            with torch.no_grad():
                vl = bce(m(va), yva).item()
            curve.append({"epoch": ep + 1, "train_loss": tl, "val_loss": vl,
                          "val_auc": roc_auc_score(yva.cpu().numpy(), predict(m, va)),
                          "grad_norm": gn_all / steps_per_epoch, "grad_norm_cell": gn_cell / steps_per_epoch})
    m.eval()
    with torch.no_grad():
        vl = bce(m(va), yva).item()
    pva = predict(m, va)
    ptr = predict(m, torch.cat([tr_r, tr_f]))
    res = {"train_loss": tl, "val_loss": vl, "val_auc": roc_auc_score(yva.cpu().numpy(), pva),
           "train_auc": roc_auc_score(np.r_[np.zeros(len(tr_r)), np.ones(len(tr_f))], ptr), "params": n_params(m)}
    sr, sf = predict(m, z(F["test_real"])), predict(m, z(F[f"test_fake_{holdout}"]))
    res.update(metrics("unseen", sr, sf))
    res["out_sd_unseen"] = float(np.r_[sr, sf].std())
    er, ef = predict(m, z(F["ext_real"])), predict(m, z(F["ext_fake"]))
    res.update(metrics("ext", er, ef))
    res.update(metrics("xarch", sr, ef))  # CelebA-HQ test reals vs StyleGAN fakes
    res["seconds"] = round(time.time() - t0, 1)
    return res, curve


PLAN = {
    "main": dict(heads=["Q", "C", "FL", "BL"], ks=[0], lrs=[LR], seeds=range(10), curves=False),
    "lowdata": dict(heads=["Q", "C"], ks=[16, 64], lrs=[LR], seeds=range(10), curves=True),
    "lrcheck": dict(heads=["Q", "C"], ks=[16], lrs=[3e-4, 1e-2], seeds=range(5), curves=True),
    "lp": dict(heads=["LP"], ks=[0], lrs=[LR], seeds=range(10), curves=False),  # LP on the extra metrics and xarch set
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=["main", "lowdata", "lrcheck"])
    ap.add_argument("--tag", default="", help="write to results_exploratory_<tag>.csv (lets several processes run in parallel)")
    ap.add_argument("--k", type=int, nargs="+", default=None, help="restrict to these training-set sizes")
    a = ap.parse_args()
    out = OUT if not a.tag else OUT.replace(".csv", f"_{a.tag}.csv")
    curves = CURVES if not a.tag else CURVES.replace(".jsonl", f"_{a.tag}.jsonl")
    dev = torch.device("cuda")
    names = ["train_real", "test_real", "ext_real", "ext_fake"] + [f"{s}_fake_{f}" for s in ("train", "test") for f in FAMS]
    F = {nm: load(128, nm) for nm in names}
    done = set()
    for fn in glob.glob(OUT.replace(".csv", "*.csv")):  # skip runs finished in any output file
        with open(fn) as f:
            for r in csv.DictReader(f):
                done.add((r["exp"], r["head"], r["k"], r["lr"], r["seed"], r["holdout"]))
    new = not os.path.exists(out)
    with open(out, "a", newline="") as f, open(curves, "a") as fc:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for exp in a.exp:
            P = PLAN[exp]
            for lr in P["lrs"]:
                for k in (a.k or P["ks"]):
                    for seed in P["seeds"]:
                        for holdout in FAMS:
                            for head in P["heads"]:
                                key = (exp, head, str(k), repr(lr), str(seed), holdout)
                                if key in done:
                                    continue
                                r, curve = run_one(F, head, 4, k, seed, holdout, lr, dev, P["curves"])
                                w.writerow(dict(exp=exp, head=head, n=4, k=k, lr=repr(lr), seed=seed, holdout=holdout, **r))
                                f.flush()
                                if curve:
                                    fc.write(json.dumps(dict(exp=exp, head=head, k=k, lr=lr, seed=seed, holdout=holdout,
                                                             curve=curve)) + "\n")
                                    fc.flush()
                                done.add(key)
                                print(f"{exp:7s} {head:2s} k {k:3d} lr {lr:g} s{seed} {holdout:10s} unseen {r['auc_unseen']:.4f} "
                                      f"ext {r['auc_ext']:.4f} xarch {r['auc_xarch']:.4f} ll {r['logloss_unseen']:.4f} "
                                      f"{r['seconds']}s", flush=True)
    print("done")


if __name__ == "__main__":
    main()
