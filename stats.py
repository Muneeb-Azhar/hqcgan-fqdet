"""Summarise results.csv: mean, SD and 95% CI per arm, plus paired (same-seed) comparisons.

Pre-declared primary endpoint: AUC under the `shared_others` protocol, HQCGAN vs matched control.
Everything else is secondary and is reported regardless of direction.

Usage:
    python stats.py --results results.csv --runs runs
Writes stats_summary.csv, stats_tests.csv, report.md and (if matplotlib is installed) seed_plot.png.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats as st

METRICS = ["auc", "acc", "f1_macro"]
COMPARISONS = [("hqcgan", "matched"), ("hqcgan", "bottleneck"), ("hqcgan", "classical"), ("bottleneck", "classical")]
EQUIV_MARGIN = {"auc": 0.01, "acc": 0.01, "f1_macro": 0.01}  # +/- 1 point


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan, np.nan
    h = st.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return max(0.0, x.mean() - h), min(1.0, x.mean() + h)  # all metrics live in [0, 1]


def boot_ci(d, n=10000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    means = rng.choice(d, (n, len(d)), replace=True).mean(1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results.csv")
    ap.add_argument("--runs", default="runs")
    args = ap.parse_args()
    df = pd.read_csv(args.results)

    summ = []
    for (proto, arm), g in df.groupby(["protocol", "arm"]):
        for m in METRICS:
            lo, hi = ci95(g[m])
            summ.append({"protocol": proto, "arm": arm, "metric": m, "n_seeds": len(g), "mean": g[m].mean(),
                         "sd": g[m].std(ddof=1), "ci95_lo": lo, "ci95_hi": hi, "min": g[m].min(), "max": g[m].max()})
    summ = pd.DataFrame(summ)

    tests = []
    for proto in df.protocol.unique():
        for m in METRICS:
            block = []
            for a, b in COMPARISONS:
                A = df[(df.protocol == proto) & (df.arm == a)].set_index("seed")[m]
                B = df[(df.protocol == proto) & (df.arm == b)].set_index("seed")[m]
                seeds = sorted(set(A.index) & set(B.index))
                if len(seeds) < 2:
                    continue
                d = (A.loc[seeds] - B.loc[seeds]).values
                t_p = st.ttest_rel(A.loc[seeds], B.loc[seeds]).pvalue if d.std() > 0 else 1.0
                w_p = st.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                blo, bhi = boot_ci(d)
                mg = EQUIV_MARGIN[m]
                block.append({"protocol": proto, "metric": m, "A": a, "B": b, "n_pairs": len(seeds),
                              "mean_diff_A_minus_B": d.mean(), "boot_ci_lo": blo, "boot_ci_hi": bhi,
                              "A_wins": int((d > 0).sum()), "paired_t_p": t_p, "wilcoxon_p": w_p,
                              "within_equiv_margin": bool(blo > -mg and bhi < mg)})
            if block:
                adj = holm([r["wilcoxon_p"] for r in block])
                for r, p in zip(block, adj):
                    r["wilcoxon_p_holm"] = p
                tests += block
    tests = pd.DataFrame(tests)

    params = []
    for f in glob.glob(os.path.join(args.runs, "*_s*", "log.json")):
        L = json.load(open(f))
        secs = [e["seconds"] for e in L["epochs"]]
        params.append({"arm": L["arm"], "seed": L["seed"], "params_D": L["params_D"],
                       "params_D_head": L["params_D_head"], "sec_per_epoch": float(np.mean(secs)) if secs else np.nan})
    params = pd.DataFrame(params)

    summ.to_csv("stats_summary.csv", index=False)
    tests.to_csv("stats_tests.csv", index=False)

    lines = ["# HQCGAN re-run: results", ""]
    lines += ["Primary endpoint (declared before running): AUC, `shared_others` protocol, HQCGAN vs matched.", ""]
    if not params.empty:
        lines += ["## Model size and cost", "", "| Arm | D params | D head params | s / epoch (mean) |", "| --- | --- | --- | --- |"]
        for arm, g in params.groupby("arm"):
            lines.append(f"| {arm} | {int(g.params_D.iloc[0]):,} | {int(g.params_D_head.iloc[0]):,} | {g.sec_per_epoch.mean():.1f} |")
        lines.append("")
    for proto in ["own", "shared_all", "shared_others", "external"]:
        s = summ[summ.protocol == proto]
        if s.empty:
            continue
        lines += [f"## Protocol: {proto}", "", "| Arm | Seeds | AUC mean ± SD [95% CI] | Acc mean ± SD [95% CI] |", "| --- | --- | --- | --- |"]
        for arm in ["classical", "bottleneck", "matched", "hqcgan"]:
            r = s[s.arm == arm].set_index("metric")
            if r.empty:
                continue
            fmt = lambda m: f"{r.loc[m, 'mean']:.4f} ± {r.loc[m, 'sd']:.4f} [{r.loc[m, 'ci95_lo']:.4f}, {r.loc[m, 'ci95_hi']:.4f}]"
            lines.append(f"| {arm} | {int(r.loc['auc', 'n_seeds'])} | {fmt('auc')} | {fmt('acc')} |")
        t = tests[(tests.protocol == proto) & (tests.metric == "auc")] if not tests.empty else tests
        if not t.empty:
            lines += ["", "| AUC: A vs B | Mean diff [95% bootstrap CI] | A wins / pairs | Wilcoxon p (Holm) | Within ±0.01 |", "| --- | --- | --- | --- | --- |"]
            for _, r in t.iterrows():
                lines.append(f"| {r.A} vs {r.B} | {r.mean_diff_A_minus_B:+.4f} [{r.boot_ci_lo:+.4f}, {r.boot_ci_hi:+.4f}] | "
                             f"{r.A_wins}/{r.n_pairs} | {r.wilcoxon_p_holm:.4f} | {'yes' if r.within_equiv_margin else 'no'} |")
        lines.append("")
    lines += ["Note: with 10 seeds the smallest possible two-sided Wilcoxon p is about 0.002; with 3 seeds it is 0.25,",
              "so a 3-seed pilot can show direction and spread but cannot reach significance."]
    open("report.md", "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        protos = [p for p in ["own", "shared_all", "shared_others", "external"] if p in df.protocol.unique()]
        arms = [a for a in ["classical", "bottleneck", "matched", "hqcgan"] if a in df.arm.unique()]
        fig, axes = plt.subplots(1, len(protos), figsize=(3.6 * len(protos), 3.4), sharey=False)
        axes = np.atleast_1d(axes)
        for ax, p in zip(axes, protos):
            for i, a in enumerate(arms):
                v = df[(df.protocol == p) & (df.arm == a)].auc.values
                ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=14, color="0.35")
                if len(v):
                    ax.hlines(v.mean(), i - 0.25, i + 0.25, color="C0", lw=2)
            ax.set_xticks(range(len(arms)), arms, rotation=30)
            ax.set_title(p)
            ax.set_ylabel("AUC (one dot per seed)")
        fig.tight_layout()
        fig.savefig("seed_plot.png", dpi=160)
        print("Saved seed_plot.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
