"""Summarise the EXPLORATORY analyses (exploratory.py, gen_quality.py) into report_exploratory.md and
figures/exploratory_lowdata.png. Same paired statistics as stats_fqdet.py (per seed, averaged over the four
held-out families; Wilcoxon, bootstrap 95% CI, wins). No multiplicity correction: these results are exploratory."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
import glob
R = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, "results_exploratory*.csv")))], ignore_index=True)
R["lr"] = R["lr"].astype(float)


def boot_ci(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def wp(d):
    d = np.asarray(d)
    return float("nan") if np.allclose(d, 0) else wilcoxon(d).pvalue


def per_seed(df, metric):
    return df.groupby(["head", "seed"])[metric].mean().unstack(0)


def paired(df, metric, a, b):
    t = per_seed(df, metric)[[a, b]].dropna()
    d = (t[a] - t[b]).values
    lo, hi = boot_ci(d)
    return (f"| {metric} | {a} vs {b} | {t[a].mean():.4f} | {t[b].mean():.4f} | {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] "
            f"| {(d > 0).sum()}/{len(d)} | {wp(d):.4f} |")


def summary(df, metrics, heads):
    t = df.groupby(["head", "seed"])[metrics].mean().groupby("head").agg(["mean", "std"])
    lines = ["| Head | " + " | ".join(metrics) + " |", "|" + " --- |" * (len(metrics) + 1)]
    for h in heads:
        if h in t.index:
            lines.append(f"| {h} | " + " | ".join(f"{t.loc[h, (m, 'mean')]:.4f} ± {t.loc[h, (m, 'std')]:.4f}"
                                                for m in metrics) + " |")
    return lines


def main():
    L = ["# Exploratory analyses (added after peer review; not pre-registered, no multiplicity correction)", ""]
    main_ = pd.concat([R[R.exp == "main"], R[R.exp == "lp"]])
    M = ["auc_unseen", "auc_ext", "auc_xarch", "logloss_unseen", "brier_unseen", "fpr999_unseen", "logloss_ext"]
    L += ["## Main setting (4 qubits, 128 px, full data): ablations, extra metrics, CelebA-HQ real vs StyleGAN fake", ""]
    L += summary(main_, M, ["Q", "C", "FL", "BL", "LP"]) + [""]
    L += ["| Metric | A vs B | mean A | mean B | Δ [95% CI] | A wins | Wilcoxon p |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for m in ["logloss_unseen", "brier_unseen", "auc_ext", "auc_xarch", "logloss_ext"]:
        for a, b in [("Q", "C"), ("Q", "FL"), ("C", "FL"), ("BL", "FL"), ("Q", "BL")]:
            if {a, b} <= set(main_["head"]):
                L.append(paired(main_, m, a, b))
    L.append("")
    # reproducibility check against the pre-registered runs
    pre = pd.read_csv(os.path.join(HERE, "results_fqdet.csv"))
    pre = pre[(pre["size"] == 128) & (pre.n == 4) & (pre.k == 0) & pre["head"].isin(["Q", "C"])]
    j = R[R.exp == "main"].merge(pre, on=["head", "seed", "holdout"], suffixes=("", "_pre"))
    L += [f"Reproducibility: {len(j)} Q/C runs repeated; max |ΔAUC unseen| = {(j.auc_unseen - j.auc_unseen_pre).abs().max():.2e}, "
          f"max |ΔAUC ext| = {(j.auc_ext - j.auc_ext_pre).abs().max():.2e}.", ""]

    # low data
    lo = R[R.exp.isin(["lowdata", "lrcheck"])]
    L += ["## Low-data study diagnostics (k images per class; same number of gradient steps as full data)", ""]
    t = lo.groupby(["lr", "k", "head", "seed"])[["train_auc", "val_auc", "auc_unseen", "train_loss", "val_loss"]].mean()
    g = t.groupby(["lr", "k", "head"]).agg(["mean", "std"])
    L += ["| lr | k | head | train AUC | val AUC | AUC unseen | train loss | val loss |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for idx, r in g.iterrows():
        L.append(f"| {idx[0]:g} | {idx[1]} | {idx[2]} | " + " | ".join(
            f"{r[(m, 'mean')]:.4f} ± {r[(m, 'std')]:.4f}" for m in ["train_auc", "val_auc", "auc_unseen", "train_loss", "val_loss"]) + " |")
    L.append("")
    for lr in sorted(lo.lr.unique()):
        for k in sorted(lo[lo.lr == lr].k.unique()):
            s = lo[(lo.lr == lr) & (lo.k == k)]
            if {"Q", "C"} <= set(s["head"]):
                L.append(f"lr {lr:g}, k {k}: " + paired(s, "auc_unseen", "Q", "C"))
    L.append("")
    L += ["### Per held-out family (AUC unseen, mean over seeds)", ""]
    pf = lo.groupby(["lr", "k", "head", "holdout"]).auc_unseen.mean().unstack()
    L += [pf.round(4).to_markdown(), ""]
    L += ["### Per seed (AUC unseen, mean over families), lr 1e-3", ""]
    ps = lo[lo.lr == 1e-3].groupby(["k", "head", "seed"]).auc_unseen.mean().unstack()
    L += [ps.round(3).to_markdown(), ""]

    # curves
    C = [json.loads(x) for fn in sorted(glob.glob(os.path.join(HERE, "curves_exploratory*.jsonl"))) for x in open(fn)]
    rows = [dict(exp=c["exp"], head=c["head"], k=c["k"], lr=c["lr"], seed=c["seed"], holdout=c["holdout"], **e)
            for c in C for e in c["curve"]]
    cv = pd.DataFrame(rows)
    agg = cv.groupby(["lr", "k", "head", "epoch"])[["train_loss", "val_loss", "val_auc", "grad_norm", "grad_norm_cell"]].mean()
    L += ["### Gradient norms (mean over steps of epoch 1 and epoch 20)", ""]
    for (lr, k, h), s in agg.groupby(level=[0, 1, 2]):
        s = s.droplevel([0, 1, 2])
        L.append(f"- lr {lr:g}, k {k}, {h}: total {s.grad_norm.iloc[0]:.3g} -> {s.grad_norm.iloc[-1]:.3g}; "
                 f"circuit/cell {s.grad_norm_cell.iloc[0]:.3g} -> {s.grad_norm_cell.iloc[-1]:.3g}; "
                 f"val AUC epoch 1 {s.val_auc.iloc[0]:.3f}, best {s.val_auc.max():.3f} (epoch {int(s.val_auc.idxmax())}), "
                 f"final {s.val_auc.iloc[-1]:.3f}")
    L.append("")

    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.0))
    col = {"Q": "#c0392b", "C": "#2471a3"}
    for (lr, k, h), s in agg.groupby(level=[0, 1, 2]):
        if lr != 1e-3:
            continue
        s = s.droplevel([0, 1, 2])
        ls = "-" if k == 16 else "--"
        lab = f"{h}, k = {k}"
        ax[0].plot(s.index, s.train_loss, ls, color=col[h], label=lab)
        ax[1].plot(s.index, s.val_loss, ls, color=col[h], label=lab)
        ax[2].plot(s.index, s.val_auc, ls, color=col[h], label=lab)
        ax[3].plot(s.index, s.grad_norm_cell, ls, color=col[h], label=lab)
    for a, t_ in zip(ax, ["(a) Training loss", "(b) Validation loss", "(c) Validation AUC", "(d) Gradient norm, circuit / cell"]):
        a.set_title(t_, fontsize=9, loc="left")
        a.set_xlabel("Epoch", fontsize=8)
        a.tick_params(labelsize=7)
    ax[0].set_yscale("log"); ax[1].set_yscale("log"); ax[3].set_yscale("log")
    ax[2].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", "exploratory_lowdata.png"), dpi=300)

    # generator quality
    gq = pd.read_csv(os.path.join(HERE, "gen_quality.csv"))
    L += ["## Generator quality in DINOv2 space (lower = closer to real CelebA-HQ)", ""]
    s = gq.groupby("arm")[["fd_dinov2", "kid"]].agg(["mean", "std"])
    L += ["| Arm | FD-DINOv2 | KID |", "| --- | --- | --- |"]
    for a, r in s.iterrows():
        L.append(f"| {a} | {r[('fd_dinov2', 'mean')]:.0f} ± {0 if np.isnan(r[('fd_dinov2', 'std')]) else r[('fd_dinov2', 'std')]:.0f} | "
                 f"{r[('kid', 'mean')]:.2f} ± {0 if np.isnan(r[('kid', 'std')]) else r[('kid', 'std')]:.2f} |")
    g2 = gq[gq.seed >= 0]
    for m in ["fd_dinov2", "kid"]:
        p = g2.pivot(index="seed", columns="arm", values=m)
        for b in ["matched", "bottleneck", "classical"]:
            d = (p.hqcgan - p[b]).values
            L.append(f"- {m}: hqcgan - {b} = {d.mean():+.2f}, hqcgan worse in {(d > 0).sum()}/10 seeds, Wilcoxon p = {wp(d):.4f}")
    L.append("")
    open(os.path.join(HERE, "report_exploratory.md"), "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
