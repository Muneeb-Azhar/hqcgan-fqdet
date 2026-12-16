"""Analyse pooled_results.csv (from pooled.py eval).

Per (arm, seed):
  pooled_unseen   : pooled detector, AUC on its held-out family, averaged over the 4 held-out families
  pooled_unseen_x : same, averaged only over families != arm (the test families the adversarial detector
                    also never saw) -> like-for-like with adv_unseen
  adv_unseen      : original adversarial detector, AUC on each family != arm, averaged
  pooled_external / adv_external : zero-shot FFHQ vs StyleGAN AUC

Tests (paired by seed, Wilcoxon, Holm within each block, bootstrap 95% CI of the mean difference):
  A. pooled vs adversarial, per arm (does pooled training fix generalisation?)
  B. under pooled training, hqcgan vs each other arm (does the quantum head help once the confound is gone?)
Writes pooled_summary.csv, pooled_tests.csv, pooled_report.md.
"""
import numpy as np
import pandas as pd
from scipy import stats as st

from stats import boot_ci, holm

ARMS = ["classical", "bottleneck", "matched", "hqcgan"]


def per_arm_seed(df):
    P = df[df.kind == "pooled"]
    A = df[df.kind == "adversarial"]
    held = P[P.test == "family_" + P.holdout]
    rows = []
    for (arm, seed), g in held.groupby(["arm", "seed"]):
        ext = P[(P.arm == arm) & (P.seed == seed) & (P.test == "external")]
        a = A[(A.arm == arm) & (A.seed == seed)]
        rows.append({
            "arm": arm, "seed": seed, "n_holdouts": len(g),
            "pooled_unseen": g.auc.mean(),
            "pooled_unseen_x": g[g.holdout != arm].auc.mean(),
            "pooled_unseen_acc": g.acc.mean(),
            "pooled_external": ext.auc.mean(),
            "pooled_external_acc": ext.acc.mean(),
            "adv_unseen": a[a.test.isin([f"family_{f}" for f in ARMS if f != arm])].auc.mean(),
            "adv_external": a[a.test == "external"].auc.mean(),
        })
    return pd.DataFrame(rows)


def paired(x, y):
    d = np.asarray(x) - np.asarray(y)
    blo, bhi = boot_ci(d)
    p = st.wilcoxon(d).pvalue if np.any(d != 0) and len(d) > 1 else 1.0
    return {"n_pairs": len(d), "mean_diff": d.mean(), "boot_lo": blo, "boot_hi": bhi, "wins": int((d > 0).sum()), "wilcoxon_p": p}


def main():
    df = pd.read_csv("pooled_results.csv")
    s = per_arm_seed(df)
    s = s[s.n_holdouts == 4]  # complete seeds only
    s.to_csv("pooled_per_seed.csv", index=False)
    cols = ["pooled_unseen", "pooled_unseen_x", "adv_unseen", "pooled_external", "adv_external", "pooled_unseen_acc"]
    summ = s.groupby("arm")[cols].agg(["mean", "std", "count"]).reindex(ARMS)
    summ.to_csv("pooled_summary.csv")

    tests = []
    for metric_p, metric_a, label in (("pooled_unseen_x", "adv_unseen", "unseen"), ("pooled_external", "adv_external", "external")):
        block = []
        for arm in ARMS:
            g = s[s.arm == arm].sort_values("seed")
            block.append({"block": f"A_pooled_vs_adversarial_{label}", "A": f"{arm} pooled", "B": f"{arm} adversarial",
                          **paired(g[metric_p], g[metric_a])})
        for r, p in zip(block, holm([r["wilcoxon_p"] for r in block])):
            r["p_holm"] = p
        tests += block
    for metric in ("pooled_unseen", "pooled_external"):
        block = []
        w = s.pivot(index="seed", columns="arm", values=metric).dropna()
        for b in ("matched", "bottleneck", "classical"):
            block.append({"block": f"B_{metric}", "A": "hqcgan", "B": b, **paired(w["hqcgan"], w[b])})
        for r, p in zip(block, holm([r["wilcoxon_p"] for r in block])):
            r["p_holm"] = p
        tests += block
    tests = pd.DataFrame(tests)
    tests.to_csv("pooled_tests.csv", index=False)

    # arm x held-out family table
    P = df[(df.kind == "pooled")]
    grid = P[P.test == "family_" + P.holdout].pivot_table(index="arm", columns="holdout", values="auc").reindex(ARMS)[ARMS]

    L = ["# Pooled-generator training (leave-one-generator-family-out)", "",
         f"Complete seeds per arm: {s.groupby('arm').size().to_dict()}", "",
         "| Arm | Adversarial, unseen families | Pooled, same test families | Pooled, all 4 held-out | Adversarial, external | Pooled, external |",
         "| --- | --- | --- | --- | --- | --- |"]
    for arm in ARMS:
        r = summ.loc[arm]
        f = lambda c: f"{r[(c, 'mean')]:.3f} ± {r[(c, 'std')]:.3f}"
        L.append(f"| {arm} | {f('adv_unseen')} | {f('pooled_unseen_x')} | {f('pooled_unseen')} | {f('adv_external')} | {f('pooled_external')} |")
    L += ["", "## Paired tests (AUC)", "", "| Block | A vs B | Mean diff [95% CI] | A wins | Wilcoxon p (Holm) |", "| --- | --- | --- | --- | --- |"]
    for _, r in tests.iterrows():
        L.append(f"| {r.block} | {r.A} vs {r.B} | {r.mean_diff:+.3f} [{r.boot_lo:+.3f}, {r.boot_hi:+.3f}] | {r.wins}/{r.n_pairs} | {r.p_holm:.4f} |")
    L += ["", "## Pooled detectors: mean AUC by held-out family", "", "| Arm | " + " | ".join(ARMS) + " |", "| --- " * 5 + "|"]
    for arm in ARMS:
        L.append(f"| {arm} | " + " | ".join(f"{grid.loc[arm, h]:.3f}" for h in ARMS) + " |")
    open("pooled_report.md", "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
