"""Statistics exactly as pre-registered (PROTOCOL Section 7) + study tables + figures.

Per seed, metrics are averaged over the four held-out families; comparisons are paired by seed.
Writes report_fqdet.md, stats_fqdet.csv and figures/fqdet_*.png|pdf.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from stats import boot_ci, holm  # same helpers as the HQCGAN study

MARGIN = 0.01


def tost(d, m=MARGIN):
    """Paired TOST: p = max of the two one-sided t-tests against -m and +m."""
    d = np.asarray(d, float)
    if d.std(ddof=1) == 0:
        return 0.0 if abs(d.mean()) < m else 1.0
    p_lo = st.ttest_1samp(d, -m, alternative="greater").pvalue
    p_hi = st.ttest_1samp(d, m, alternative="less").pvalue
    return float(max(p_lo, p_hi))


def wilcox(d):
    d = np.asarray(d, float)
    return float(st.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0


def per_seed(df, size, n, head, k, metric):
    g = df[(df["size"] == size) & (df.n == n) & (df["head"] == head) & (df.k == k)]
    full = g.groupby("seed").holdout.count()
    g = g[g.seed.isin(full[full == 4].index)]
    return g.groupby("seed")[metric].mean()


def compare(df, a, b, metric, size=128, n=4, k=0):
    A = per_seed(df, size, a[1], a[0], k, metric)
    B = per_seed(df, size, b[1], b[0], k, metric)
    s = sorted(set(A.index) & set(B.index))
    if len(s) < 2:
        return None
    d = (A.loc[s] - B.loc[s]).values
    lo, hi = boot_ci(d)
    return {"metric": metric, "A": a[0], "B": b[0], "n_seeds": len(s), "mean_A": A.loc[s].mean(), "mean_B": B.loc[s].mean(),
            "diff": d.mean(), "ci_lo": lo, "ci_hi": hi, "A_wins": int((d > 0).sum()), "ties": int((d == 0).sum()),
            "wilcoxon_p": wilcox(d), "tost_p": tost(d)}


def main():
    df = pd.read_csv(os.path.join(HERE, "results_fqdet.csv"))
    L = ["# FQ-Det results (pre-registered analysis)", ""]
    rows = []

    # ---- primary
    p = compare(df, ("Q", 4), ("C", 4), "auc_unseen")
    if p:
        rows.append({"family": "primary", **p})
        L += ["## Primary endpoint: Q vs C, AUC on unseen families (4 qubits, 128 px, full data)", "",
              f"Q {p['mean_A']:.4f} vs C {p['mean_B']:.4f}; diff {p['diff']:+.4f} [95% CI {p['ci_lo']:+.4f}, {p['ci_hi']:+.4f}], "
              f"Q wins {p['A_wins']}/{p['n_seeds']} (ties {p['ties']}); Wilcoxon p = {p['wilcoxon_p']:.4f}; "
              f"TOST (±{MARGIN}) p = {p['tost_p']:.4f}", ""]

    # ---- secondary (Holm within this family)
    sec = [compare(df, ("Q", 4), ("C", 4), "auc_ext"), compare(df, ("Q", 4), ("Qnoent", 4), "auc_unseen"),
           compare(df, ("Q", 4), ("Qnoent", 4), "auc_ext"), compare(df, ("Q", 4), ("LP", 0), "auc_unseen"),
           compare(df, ("Q", 4), ("LP", 0), "auc_ext"), compare(df, ("Q", 4), ("C", 4), "tpr1_ext"),
           compare(df, ("Q", 4), ("C", 4), "acc_ext"), compare(df, ("Q", 4), ("C", 4), "ece_ext")]
    sec = [r for r in sec if r]
    if sec:
        for r, ph in zip(sec, holm([r["wilcoxon_p"] for r in sec])):
            r["wilcoxon_p_holm"] = ph
            rows.append({"family": "secondary", **r})
        L += ["## Secondary comparisons (Holm-corrected)", "", "| Metric | A vs B | A | B | diff [95% CI] | A wins | p (Holm) | TOST p |",
              "|---|---|---|---|---|---|---|---|"]
        for r in sec:
            L.append(f"| {r['metric']} | {r['A']} vs {r['B']} | {r['mean_A']:.4f} | {r['mean_B']:.4f} | {r['diff']:+.4f} "
                     f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | {r['A_wins']}/{r['n_seeds']} | {r['wilcoxon_p_holm']:.4f} | {r['tost_p']:.4f} |")
        L.append("")

    # ---- summary of every configuration
    L += ["## All configurations (mean ± SD over seeds, each seed averaged over 4 held-out families)", "",
          "| size | qubits | head | k/class | seeds | AUC unseen | AUC external | TPR@1%FPR ext | acc ext | label-swap check |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for (size, n, head, k), g in df.groupby(["size", "n", "head", "k"]):
        ps = g.groupby("seed")[["auc_unseen", "auc_ext", "tpr1_ext", "acc_ext"]].mean()
        swap = np.abs(g.auc_ext_swapped - (1 - g.auc_ext)).max()
        L.append(f"| {size} | {n or '-'} | {head} | {k or 'full'} | {len(ps)} | {ps.auc_unseen.mean():.4f} ± {ps.auc_unseen.std():.4f} | "
                 f"{ps.auc_ext.mean():.4f} ± {ps.auc_ext.std():.4f} | {ps.tpr1_ext.mean():.3f} | {ps.acc_ext.mean():.3f} | "
                 f"{'ok' if swap < 1e-9 else f'FAIL {swap:.1e}'} |")
    L.append("")

    # ---- studies: Q vs C at each setting (descriptive + Wilcoxon, Holm within each study)
    for title, cfgs in [("Qubit study (128 px, full data)", [(128, n, 0) for n in (2, 4, 6, 8)]),
                        ("Training-set-size study (4 qubits, 128 px)", [(128, 4, k) for k in (16, 64, 256, 1024, 0)]),
                        ("Image-size study (4 qubits, full data)", [(64, 4, 0), (128, 4, 0)])]:
        res = []
        for size, n, k in cfgs:
            for metric in ("auc_unseen", "auc_ext"):
                r = compare(df, ("Q", n), ("C", n), metric, size=size, n=n, k=k)
                if r:
                    res.append({"study": title, "size": size, "n": n, "k": k, **r})
        if not res:
            continue
        for r, ph in zip(res, holm([r["wilcoxon_p"] for r in res])):
            r["wilcoxon_p_holm"] = ph
            rows.append({"family": "study", **r})
        L += [f"## {title}: Q vs C", "", "| size | qubits | k/class | metric | Q | C | diff [95% CI] | Q wins | p (Holm) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in res:
            L.append(f"| {r['size']} | {r['n']} | {r['k'] or 'full'} | {r['metric']} | {r['mean_A']:.4f} | {r['mean_B']:.4f} | "
                     f"{r['diff']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | {r['A_wins']}/{r['n_seeds']} | {r['wilcoxon_p_holm']:.4f} |")
        L.append("")
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "stats_fqdet.csv"), index=False)
    open(os.path.join(HERE, "report_fqdet.md"), "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))
    figures(df)


COL = {"Q": "#2166ac", "C": "#b2182b", "Qnoent": "#67a9cf", "LP": "#4d4d4d"}
LAB = {"Q": "Q (quantum)", "C": "C (matched classical)", "Qnoent": "Q-noent", "LP": "LP (linear probe)"}
MK = {"Q": "o", "C": "s", "Qnoent": "D", "LP": "^"}
LS = {"Q": "-", "C": "--", "Qnoent": "-.", "LP": ":"}
MET = {"auc_unseen": "AUC, unseen DCGAN family", "auc_ext": "AUC, external (FFHQ vs StyleGAN)"}


def _save(fig, name):
    d = os.path.join(HERE, "figures")
    os.makedirs(d, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(d, f"{name}.{ext}"), dpi=300, bbox_inches="tight")


def figures(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

    # 1. main experiment: per-seed points + mean ± SD
    heads = [("Q", 4), ("C", 4), ("Qnoent", 4), ("LP", 0)]
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.8))
    for ax, m in zip(axs, MET):
        for i, (h, n) in enumerate(heads):
            v = per_seed(df, 128, n, h, 0, m)
            if len(v):
                ax.scatter(i + np.random.default_rng(0).uniform(-.12, .12, len(v)), v, s=10, color=COL[h], alpha=.6)
                ax.errorbar(i + .28, v.mean(), v.std(), fmt=MK[h], color=COL[h], capsize=3, ms=4.5)
        ax.axhline(.5, ls=":", c="grey", lw=.8)
        ax.set_xticks(range(4), [LAB[h].split(" (")[0] for h, _ in heads])
        ax.set_title(MET[m], fontsize=9)
        ax.set_ylabel("ROC-AUC")
    fig.tight_layout()
    _save(fig, "fqdet_main")
    plt.close(fig)

    # 2. qubit study, 3. training-set-size study, 4. image-size study
    def curve(name, xs, key, xlabel, logx=False, xt=None):
        fig, axs = plt.subplots(1, 2, figsize=(7, 2.8))
        for ax, m in zip(axs, MET):
            for h in ("Q", "C", "LP"):
                pts = [(x, per_seed(df, *key(x, h), m)) for x in xs]
                pts = [(x, v) for x, v in pts if len(v)]
                if not pts:
                    continue
                x, v = zip(*pts)
                ax.errorbar(x, [a.mean() for a in v], [a.std() for a in v], marker=MK[h], ms=4.5, capsize=3, color=COL[h], label=LAB[h], ls=LS[h])
            ax.axhline(.5, ls=":", c="grey", lw=.8)
            if logx:
                ax.set_xscale("log")
            if xt:
                ax.set_xticks(xt[0], xt[1])
            ax.set_xlabel(xlabel)
            ax.set_ylabel("ROC-AUC")
            ax.set_title(MET[m], fontsize=9)
        axs[0].legend(frameon=False, fontsize=7)
        fig.tight_layout()
        _save(fig, name)
        plt.close(fig)

    lp = lambda h, n: 0 if h == "LP" else n
    curve("fqdet_qubits", (2, 4, 6, 8), lambda x, h: (128, lp(h, x), h, 0), "number of qubits / units (LP: all features)", xt=((2, 4, 6, 8), ("2", "4", "6", "8")))
    ks = (16, 64, 256, 1024, 21600)
    curve("fqdet_trainsize", ks, lambda x, h: (128, lp(h, 4), h, 0 if x == 21600 else x), "training images per class", logx=True,
          xt=(ks, ("16", "64", "256", "1024", "full")))
    curve("fqdet_imagesize", (64, 128), lambda x, h: (x, lp(h, 4), h, 0), "image size before 224 resize (px)", xt=((64, 128), ("64", "128")))


if __name__ == "__main__":
    main()

