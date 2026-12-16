"""Pooled-generator training: does training against MANY generators fix the unseen-generator failure?

Design (leave-one-generator-family-out, LOFO):
  * A generator family = all 10 trained generators of one arm in runs_ln (classical, bottleneck, matched,
    hqcgan). Families differ in the discriminator they were trained against, so their artifacts differ.
  * For each detector architecture A (the 4 discriminator arms), held-out family H and seed s, a fresh
    discriminator (same init as train.py, LayerNorm head) is trained as a plain supervised classifier:
        real CelebA-HQ train images  vs  fakes from the 30 generators of the 3 families != H.
    No generator is updated. Family H is never seen in training.
  * Test: real CelebA-HQ test images vs fresh fakes from family H (600 from each of its 10 generators,
    different noise from training) -> "held-out family" AUC. Also scored: the zero-shot external set.
  * Baseline: the original adversarial discriminators (runs_ln) scored on exactly the same test sets.

Hyperparameters as train.py (Adam 2e-4, beta1 0.5, batch 128 real + 128 fake, BCE); fixed epoch count,
final epoch used (no checkpoint picking).

Usage:
    python pooled.py gen                         # pre-generate fake pools (once)
    python pooled.py train --seeds 0 1 2 ...     # resumable, finished runs are skipped
    python pooled.py eval                        # writes pooled_results.csv
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from evaluate import generate, load_folder, metrics, scores
from models import ARMS, Discriminator, Generator, QuantumLayerTorch, count_params, keras_like_init
from train import Z_DIM, set_seed, to_float

FAMILIES = ("classical", "bottleneck", "matched", "hqcgan")
N_GEN_SEEDS = 10
TRAIN_PER_G, TEST_PER_G = 2400, 600
TRAIN_NOISE, TEST_NOISE = 31000000, 41000000
OUT = "pooled"


def load_G(arm, seed, runs, dev):
    G = Generator(Z_DIM).to(dev)
    G.load_state_dict(torch.load(os.path.join(runs, f"{arm}_s{seed}", "G.pt"), map_location=dev))
    return G.eval()


def cmd_gen(a, dev):
    os.makedirs(OUT, exist_ok=True)
    for fi, fam in enumerate(FAMILIES):
        for split, per, base in (("train", TRAIN_PER_G, TRAIN_NOISE), ("test", TEST_PER_G, TEST_NOISE)):
            path = os.path.join(OUT, f"fakes_{split}_{fam}.npy")
            if os.path.exists(path):
                continue
            arr = np.concatenate([generate(load_G(fam, s, a.runs, dev), per, base + 100 * fi + s, dev)
                                  for s in range(N_GEN_SEEDS)])
            np.save(path, arr)
            print(f"{path}: {arr.shape}", flush=True)


def train_one(arm, holdout, seed, real, fakes, epochs, dev):
    set_seed(seed)
    D = Discriminator(arm, head_norm="layernorm").to(dev)
    keras_like_init(D)
    if arm == "hqcgan":
        with torch.no_grad():
            next(m for m in D.head if isinstance(m, QuantumLayerTorch)).weights.uniform_(0, 2 * np.pi)
    opt = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    g = torch.Generator(device=dev).manual_seed(seed)
    n, nf, B = real.shape[0], fakes.shape[0], 128
    log = {"arm": arm, "holdout": holdout, "seed": seed, "params_D": count_params(D),
           "train_families": [f for f in FAMILIES if f != holdout], "n_fake_pool": nf, "epochs": []}
    for ep in range(epochs):
        t0 = time.time()
        D.train()
        pr = torch.randperm(n, device=dev, generator=g)
        pf = torch.randperm(nf, generator=torch.Generator().manual_seed(seed * 1000 + ep))
        tot, nb = {"loss": 0.0, "d_real": 0.0, "d_fake": 0.0, "logit_std": 0.0}, 0
        for i in range(0, n - B + 1, B):
            x = to_float(real[pr[i:i + B]])
            f = to_float(fakes[pf[i:i + B].to(fakes.device)])
            opt.zero_grad(set_to_none=True)
            lr_, lf_ = D(x), D(f)
            loss = bce(lr_, torch.ones_like(lr_)) + bce(lf_, torch.zeros_like(lf_))
            loss.backward()
            opt.step()
            tot["loss"] += loss.item()
            tot["d_real"] += torch.sigmoid(lr_).mean().item()
            tot["d_fake"] += torch.sigmoid(lf_).mean().item()
            tot["logit_std"] += torch.cat([lr_, lf_]).std().item()
            nb += 1
        rec = {k: v / nb for k, v in tot.items()}
        rec.update(epoch=ep + 1, seconds=round(time.time() - t0, 1))
        log["epochs"].append(rec)
        print(f"[{arm} h={holdout} s{seed}] ep {ep + 1:2d} loss {rec['loss']:.4f} D(real) {rec['d_real']:.3f} "
              f"D(fake) {rec['d_fake']:.3f} sd {rec['logit_std']:.2f} {rec['seconds']}s", flush=True)
    return D, log


def cmd_train(a, dev):
    real = torch.from_numpy(np.load(os.path.join(a.data_dir, "train_real.npy"))).to(dev)
    pools = {f: np.load(os.path.join(OUT, f"fakes_train_{f}.npy")) for f in FAMILIES}
    for seed in a.seeds:  # seed-first: an interrupted study still has complete paired seeds
        for holdout in FAMILIES:
            fakes = None
            for arm in a.arms:
                d = os.path.join(OUT, "runs", f"{arm}_h{holdout}_s{seed}")
                if os.path.exists(os.path.join(d, "D.pt")):
                    continue
                if fakes is None:  # 72k uint8 images (3.5 GB) kept on the GPU next to the 24k reals
                    fakes = torch.from_numpy(np.concatenate([pools[f] for f in FAMILIES if f != holdout])).to(dev)
                D, log = train_one(arm, holdout, seed, real, fakes, a.epochs, dev)
                os.makedirs(d, exist_ok=True)
                torch.save(D.state_dict(), os.path.join(d, "D.pt"))
                json.dump(log, open(os.path.join(d, "log.json"), "w"), indent=1)


def cmd_eval(a, dev):
    real_test = np.load(os.path.join(a.data_dir, "test_real.npy"))
    tests = {f: np.load(os.path.join(OUT, f"fakes_test_{f}.npy")) for f in FAMILIES}
    ext_r, ext_f = load_folder("external_data/real"), load_folder("external_data/fake")
    rows = []

    def score_all(D, base):
        D.eval()
        sr = scores(D, real_test, dev)
        for fam, x in tests.items():
            sf = scores(D, x, dev)
            rows.append({**base, "test": f"family_{fam}", **metrics(sr, sf)})
            if base["kind"] == "adversarial":  # family minus the detector's own generator
                keep = np.ones(len(x), bool)
                if fam == base["arm"]:
                    keep[base["seed"] * TEST_PER_G:(base["seed"] + 1) * TEST_PER_G] = False
                rows.append({**base, "test": f"family_{fam}_noown", **metrics(sr, sf[keep])})
        rows.append({**base, "test": "external", **metrics(scores(D, ext_r, dev), scores(D, ext_f, dev))})

    for d in sorted(glob.glob(os.path.join(OUT, "runs", "*_h*_s*"))):
        if not os.path.exists(os.path.join(d, "D.pt")):
            continue
        arm, rest = os.path.basename(d).split("_h", 1)
        holdout, seed = rest.rsplit("_s", 1)
        D = Discriminator(arm, head_norm="layernorm").to(dev)
        D.load_state_dict(torch.load(os.path.join(d, "D.pt"), map_location=dev))
        score_all(D, {"kind": "pooled", "arm": arm, "holdout": holdout, "seed": int(seed)})
        print("pooled", os.path.basename(d), flush=True)
    for arm in ARMS:
        for seed in range(N_GEN_SEEDS):
            d = os.path.join(a.runs, f"{arm}_s{seed}")
            D = Discriminator(arm, head_norm="layernorm").to(dev)
            D.load_state_dict(torch.load(os.path.join(d, "D.pt"), map_location=dev))
            score_all(D, {"kind": "adversarial", "arm": arm, "holdout": "", "seed": seed})
            print("adversarial", os.path.basename(d), flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv("pooled_results.csv", index=False)
    print("wrote pooled_results.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "train", "eval"])
    ap.add_argument("--runs", default="runs_ln")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--epochs", type=int, default=10)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    {"gen": cmd_gen, "train": cmd_train, "eval": cmd_eval}[a.cmd](a, dev)


if __name__ == "__main__":
    main()
