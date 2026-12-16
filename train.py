"""Train one GAN run: one discriminator arm, one seed. Hyperparameters follow Table I of the paper:
Adam lr 2e-4, beta1 0.5, batch 128, 50 epochs, binary cross-entropy.

Usage:
    python train.py --arm hqcgan --seed 0
    python train.py --arm classical --seed 0 --epochs 50 --data-dir data --out runs

Outputs runs/<arm>_s<seed>/: G.pt, D.pt (final epoch only - no checkpoint picking), log.json.
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

from models import ARMS, HEAD_NORMS, Discriminator, Generator, QuantumLayerTorch, count_params, keras_like_init

Z_DIM = 100


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def to_float(batch_u8):
    """uint8 NHWC -> float NCHW in [-1, 1] (paper: normalised to [-1, 1])."""
    return batch_u8.permute(0, 3, 1, 2).float().div(127.5).sub(1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--beta1", type=float, default=0.5)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--q-backend", default="torch", choices=["torch", "pennylane"])
    ap.add_argument("--head-norm", default="none", choices=HEAD_NORMS,
                    help="layernorm before the 6-unit tanh (prevents saturation collapse); none = paper as written")
    ap.add_argument("--max-batches", type=int, default=0, help="debug: stop each epoch after N batches")
    args = ap.parse_args()

    run_dir = os.path.join(args.out, f"{args.arm}_s{args.seed}")
    if os.path.exists(os.path.join(run_dir, "D.pt")):
        with open(os.path.join(run_dir, "log.json")) as f:
            done_norm = json.load(f)["args"].get("head_norm", "none")
        if done_norm != args.head_norm:
            raise SystemExit(f"{run_dir} was trained with --head-norm {done_norm}, not {args.head_norm}; "
                             f"use a different --out folder")
        print(f"{run_dir} already finished; skipping")
        return
    os.makedirs(run_dir, exist_ok=True)

    set_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real = torch.from_numpy(np.load(os.path.join(args.data_dir, "train_real.npy"))).to(dev)  # uint8 on device
    n = real.shape[0]

    G, D = Generator(Z_DIM).to(dev), Discriminator(args.arm, args.q_backend, head_norm=args.head_norm).to(dev)
    keras_like_init(G)
    keras_like_init(D)
    if args.arm == "hqcgan" and args.q_backend == "torch":
        with torch.no_grad():  # init quantum weights uniform [0, 2pi) like PennyLane, after glorot pass
            next(m for m in D.head if isinstance(m, QuantumLayerTorch)).weights.uniform_(0, 2 * np.pi)
    opt_g = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    bce = nn.BCEWithLogitsLoss()
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    log = {"arm": args.arm, "seed": args.seed, "params_D": count_params(D), "params_D_head": count_params(D.head),
           "params_G": count_params(G), "device": str(dev), "args": vars(args), "epochs": []}
    print(f"[{args.arm} s{args.seed}] D params {log['params_D']:,} (head {log['params_D_head']:,}), G params {log['params_G']:,}")

    for ep in range(args.epochs):
        t0 = time.time()
        G.train(); D.train()
        perm = torch.randperm(n, device=dev, generator=gen)
        sums = {"d_loss": 0.0, "g_loss": 0.0, "d_real": 0.0, "d_fake": 0.0, "logit_std": 0.0}
        nb = 0
        for i in range(0, n - args.batch + 1, args.batch):  # drop last partial batch
            x = to_float(real[perm[i:i + args.batch]])
            b = x.shape[0]
            z = torch.randn(b, Z_DIM, device=dev, generator=gen)
            fake = G(z)

            # discriminator step
            opt_d.zero_grad(set_to_none=True)
            lr_, lf_ = D(x), D(fake.detach())
            d_loss = bce(lr_, torch.ones_like(lr_)) + bce(lf_, torch.zeros_like(lf_))
            d_loss.backward()
            opt_d.step()

            # generator step
            opt_g.zero_grad(set_to_none=True)
            lg = D(fake)
            g_loss = bce(lg, torch.ones_like(lg))
            g_loss.backward()
            opt_g.step()

            sums["d_loss"] += d_loss.item(); sums["g_loss"] += g_loss.item()
            sums["d_real"] += torch.sigmoid(lr_).mean().item(); sums["d_fake"] += torch.sigmoid(lf_).mean().item()
            sums["logit_std"] += torch.cat([lr_, lf_]).std().item()  # ~0 = dead discriminator
            nb += 1
            if args.max_batches and nb >= args.max_batches:
                break
        rec = {k: v / max(nb, 1) for k, v in sums.items()}
        rec.update(epoch=ep + 1, seconds=round(time.time() - t0, 2))
        log["epochs"].append(rec)
        print(f"[{args.arm} s{args.seed}] ep {ep + 1:3d}  D {rec['d_loss']:.3f}  G {rec['g_loss']:.3f}  "
              f"D(real) {rec['d_real']:.3f}  D(fake) {rec['d_fake']:.3f}  logit sd {rec['logit_std']:.3f}  {rec['seconds']}s")
        if rec["logit_std"] < 1e-3:
            print(f"[{args.arm} s{args.seed}] WARNING: discriminator output is constant (dead head)")

    torch.save(G.state_dict(), os.path.join(run_dir, "G.pt"))
    torch.save(D.state_dict(), os.path.join(run_dir, "D.pt"))
    with open(os.path.join(run_dir, "log.json"), "w") as f:
        json.dump(log, f, indent=1)


if __name__ == "__main__":
    main()
