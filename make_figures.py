"""Publication figures and tables for the HQCGAN re-run (IEEE and Elsevier layouts).

    python make_figures.py                                   # final study: results.csv + runs_ln
    python make_figures.py --results results_pilot_ln.csv    # drafts from the 3-seed pilot
    python make_figures.py --style ieee                      # one layout only (default: both)

Everything is rebuilt from saved files (results.csv, run logs, models, scores.npz), so it can be re-run at
any time without retraining. Output: figures/<style>/<name>.pdf (vector, for the paper) and .png (300 dpi),
plus LaTeX tables (booktabs).

  fig1_architecture      shared discriminator body and the four heads compared
  fig2_circuit           the 6-qubit, depth-2 variational circuit, stages annotated
  fig3_training_collapse D(real) - D(fake) per epoch: paper head collapses, LayerNorm head does not
  fig4_samples           generated faces per arm, paper head vs LayerNorm head
  fig5_own_vs_unseen     AUC on the run's own generator vs on generators it never trained against
  fig6_cross_generator   (a) discriminator arm x generator arm AUC, (b) how detectable each arm's fakes are
  fig7_roc               ROC on unseen generators, linear and low-false-positive (log) views
  fig8_seeds             AUC per seed with mean and 95% CI, every protocol
  figS1_cross_full       supplementary: every discriminator x every generator
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = ["classical", "bottleneck", "matched", "hqcgan"]
LABEL = {"classical": "Classical", "bottleneck": "Bottleneck", "matched": "Matched", "hqcgan": "HQCGAN"}
COLOR = {"classical": "#6E6E6E", "bottleneck": "#E69F00", "matched": "#0072B2", "hqcgan": "#D55E00"}  # Okabe-Ito
LIGHT = {"classical": "#E4E4E4", "bottleneck": "#FBE8BF", "matched": "#CCE3F0", "hqcgan": "#F7D7C4"}
PROTO = {"own": "Own generator", "shared_all": "Shared pool (all)", "shared_others": "Unseen generators",
         "external": "External (FFHQ vs StyleGAN)"}

# column widths in inches: IEEE 3.5 / 7.16; Elsevier 90 mm / 190 mm
STYLES = {"ieee": {"col1": 3.5, "col2": 7.16}, "elsevier": {"col1": 3.54, "col2": 7.48},
          # Springer Nature (Discover): drawn at ~80% of print width and scaled up in LaTeX, so 6-7 pt text prints at ~8 pt
          "springer": {"col1": 3.3, "col2": 6.7}}
BOXSCALE = [1.0]  # Arial is wider than Times: box labels are shrunk in the springer style
SANS = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "mathtext.fontset": "dejavusans"}
W = dict(STYLES["ieee"])

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.linewidth": 0.35,
    "grid.color": "#D9D9D9", "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.1,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print("  wrote", name)


def panel(ax, letter, x=-0.14, y=1.04):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def runs_in(runs_dir, keep=None):
    """[(arm, seed, dir)] of finished runs, ordered by arm then seed; `keep` = set of (arm, seed) to use."""
    out = []
    if not runs_dir or not os.path.isdir(runs_dir):
        return out
    for d in os.listdir(runs_dir):
        p = os.path.join(runs_dir, d)
        if "_s" in d and os.path.exists(os.path.join(p, "D.pt")):
            arm, s = d.rsplit("_s", 1)
            if arm in ARMS and (keep is None or (arm, int(s)) in keep):
                out.append((arm, int(s), p))
    return sorted(out, key=lambda r: (ARMS.index(r[0]), r[1]))


def head_norm_of(run_dir):
    with open(os.path.join(run_dir, "log.json")) as f:
        return json.load(f)["args"].get("head_norm", "none")


def ci95(x):
    from scipy import stats as st

    x = np.asarray(x, float)
    if len(x) < 2:
        return x.mean(), x.mean()
    h = st.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return max(0.0, x.mean() - h), min(1.0, x.mean() + h)


# ================================================================ fig 1: architecture
def _box(ax, x, y, w, h, text, fc, ec, fs=6.3, bold=False, lw=0.7):
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=fs * BOXSCALE[0], fontweight="bold" if bold else "normal",
            linespacing=1.15)


def _arrow(ax, x0, y0, x1, y1, color="#404040"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, lw=0.7, color=color,
                                 shrinkA=0, shrinkB=0))


def fig_architecture(out):
    fig, ax = plt.subplots(figsize=(W["col2"], W["col2"] * 0.42))
    ax.set_xlim(0, 101)
    ax.set_ylim(-7, 40)
    ax.axis("off")
    # shared body
    body = [("Image\n3$\\times$128$^2$", "#FFFFFF"), ("Conv 64\n4$\\times$4, s2", "#F2F2F2"),
            ("Conv 128\n+ BN", "#F2F2F2"), ("Conv 256\n+ BN", "#F2F2F2"), ("Flatten\n65,536", "#FFFFFF")]
    bw, gap, yb = 7.4, 1.9, 20
    for i, (t, fc) in enumerate(body):
        x = 0.5 + i * (bw + gap)
        _box(ax, x, yb, bw, 9, t, fc, "#404040")
        if i:
            _arrow(ax, x - gap, yb, x, yb)
    body_end = 0.5 + 5 * bw + 4 * gap
    ax.add_patch(Rectangle((0, 12.2), body_end + 0.5, 15.6, fc="none", ec="#9A9A9A", lw=0.6, ls=(0, (3, 2))))
    ax.text(body_end / 2, 29.2, "Shared discriminator body (identical in all four arms)", ha="center", fontsize=7,
            style="italic", color="#404040")
    ax.text(body_end / 2, 10.6, "LeakyReLU(0.2) and dropout 0.3 after every convolution", ha="center", fontsize=6.3,
            color="#606060")
    # heads
    heads = {
        "classical": [("Dense 1", None)],
        "bottleneck": [("Dense 6", None), ("LN", "ln"), ("tanh", None), ("Dense 1", None)],
        "matched": [("Dense 6", None), ("LN", "ln"), ("tanh", None), ("Dense 6\n+ tanh", "key"), ("Dense 1", None)],
        "hqcgan": [("Dense 6", None), ("LN", "ln"), ("tanh", None), ("VQC\n6 qubits, d=2", "key"), ("Dense 1", None)],
    }
    rows_y = {"classical": 34.5, "bottleneck": 24.5, "matched": 14.5, "hqcgan": 4.5}
    xh, hw, hg, hh, kw = 53.0, 6.2, 1.5, 5.6, 8.6  # kw: width of the highlighted block
    xbranch = body_end + 2.6
    _arrow(ax, body_end, yb, xbranch, yb)
    ax.plot([xbranch, xbranch], [rows_y["hqcgan"], rows_y["classical"]], color="#404040", lw=0.7)
    for arm, blocks in heads.items():
        y = rows_y[arm]
        _arrow(ax, xbranch, y, xh, y)
        ax.text(xh - 0.6, y + hh / 2 + 0.6, LABEL[arm], fontsize=7, fontweight="bold", color=COLOR[arm], va="bottom")
        x = xh
        for j, (t, kind) in enumerate(blocks):
            if kind == "key":
                fc, ec, lw = COLOR[arm], COLOR[arm], 0.9
            elif kind == "ln":
                fc, ec, lw = "#FFFFFF", COLOR[arm], 0.9
            else:
                fc, ec, lw = LIGHT[arm], COLOR[arm], 0.7
            bw_ = kw if kind == "key" else hw
            _box(ax, x, y, bw_, hh, t, fc, ec, fs=5.8 if kind == "key" else 6, bold=kind == "key", lw=lw)
            if kind == "key":
                ax.texts[-1].set_color("white")
            if kind == "ln":
                ax.patches[-1].set_linestyle((0, (2, 1.2)))
            x += bw_
            if j < len(blocks) - 1:
                _arrow(ax, x, y, x + hg, y)
                x += hg
        _arrow(ax, x, y, x + 2.2, y)
        ax.text(x + 2.7, y, "logit", fontsize=6.3, va="center", color="#404040")
    ax.text(101, -6.8, "LN = LayerNorm added in this work (dashed); the paper's head is the same without LN.\n"
            "Filled block = the only component that differs between Matched and HQCGAN.",
            fontsize=6, ha="right", va="bottom", color="#505050", linespacing=1.3)
    save(fig, out, "fig1_architecture")


# ================================================================ fig 2: circuit
def fig_circuit(out):
    try:
        import pennylane as qml
        import torch

        from models import N_QUBITS, Q_DEPTH, make_pennylane_qnode
    except Exception as e:
        print("  skipped fig2_circuit:", e)
        return
    qnode = make_pennylane_qnode(N_QUBITS)
    fig, ax = qml.draw_mpl(qnode, decimals=None, level="device", style="black_white", fontsize=7,
                           wire_options={"linewidth": 0.8})(torch.zeros(N_QUBITS), torch.zeros(Q_DEPTH, N_QUBITS))
    fig.set_size_inches(W["col2"], W["col2"] * 0.36)
    # gate columns: 0 embedding, 1 layer-1 RY, 2-7 layer-1 CNOT ring, 8 layer-2 RY, 9-14 ring, 15 measurement
    stages = [(-0.45, 0.45, "Angle embedding\n$R_Y(x_i)$, $x_i\\in[-1,1]$", "#EDEDED"),
              (0.55, 7.45, "Layer 1: trainable $R_Y(\\theta_{1,i})$ + CNOT ring", "#D6E6F2"),
              (7.55, 14.45, "Layer 2: trainable $R_Y(\\theta_{2,i})$ + CNOT ring", "#D6E6F2"),
              (14.55, 15.45, "Readout\n$\\langle Z_i\\rangle$", "#EDEDED")]
    for x0, x1, text, c in stages:
        ax.axvspan(x0, x1, ymin=0.02, ymax=0.9, color=c, alpha=0.55, lw=0, zorder=-5)
        ax.text((x0 + x1) / 2, -0.75, text, ha="center", va="bottom", fontsize=6.8, linespacing=1.15)
    for t in ax.texts:  # wire labels 0..5 -> q0..q5
        if t.get_text().strip().isdigit() and t.get_position()[0] < -0.5:
            t.set_text(f"$q_{{{t.get_text().strip()}}}$")
            t.set_fontsize(8)
    ax.set_ylim(N_QUBITS - 0.4, -1.55)
    save(fig, out, "fig2_circuit")


# ================================================================ fig 3: training collapse
def fig_collapse(collapsed_runs, runs, out):
    panels = [("Paper head (as published)", collapsed_runs), ("With LayerNorm (this work)", runs)]
    panels = [p for p in panels if p[1]]
    fig, axes = plt.subplots(1, len(panels), figsize=(W["col2"], 2.35), sharey=True, squeeze=False)
    axes = axes[0]
    for k, (ax, (title, rs)) in enumerate(zip(axes, panels)):
        ax.axhspan(5e-5, 1e-3, color="#F4CCCC", alpha=0.45, lw=0)
        for arm, seed, d in rs:
            ep = json.load(open(os.path.join(d, "log.json")))["epochs"]
            y = [max(abs(r["d_real"] - r["d_fake"]), 1e-4) for r in ep]
            ax.plot(range(1, len(y) + 1), y, color=COLOR[arm], lw=0.9, alpha=0.9)
        ax.set_yscale("log")
        ax.set_ylim(5e-5, 2)
        ax.set_xlim(0, 51)
        # "dead" = still inside the dead band over the last 5 epochs (a transient dip that recovers is not counted)
        n_dead = sum(1 for a, s, d in rs if a != "classical" and
                     max(abs(r["d_real"] - r["d_fake"]) for r in json.load(open(os.path.join(d, "log.json")))["epochs"][-5:]) < 1e-3)
        n_tot = sum(1 for a, _, _ in rs if a != "classical")
        ax.set_title(f"{title}\n", linespacing=1.0)
        ax.text(0.5, 1.015, f"{n_dead}/{n_tot} non-classical discriminators dead at end of training", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=7, color="#8B1A1A" if n_dead else "#1B5E20")
        ax.set_xlabel("Epoch")
        panel(ax, "ab"[k], x=-0.12 if k == 0 else -0.04, y=1.1)
    axes[0].set_ylabel("Mean $D$(real) $-$ mean $D$(fake)")
    axes[-1].text(50, 2.2e-4, "dead discriminator (constant output)", fontsize=6.5, color="#8B1A1A", ha="right",
                  va="center")
    handles = [Line2D([], [], color=COLOR[a], lw=1.5, label=LABEL[a]) for a in ARMS]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.13))
    fig.subplots_adjust(wspace=0.08)
    save(fig, out, "fig3_training_collapse")


# ================================================================ fig 4: samples
def _strip(imgs, pad=4):
    h, w, c = imgs[0].shape
    canvas = np.full((h, len(imgs) * w + (len(imgs) - 1) * pad, c), 255, np.uint8)
    for i, im in enumerate(imgs):
        canvas[:, i * (w + pad):i * (w + pad) + w] = im
    return canvas


def fig_samples(collapsed_runs, runs, out, n=4, seed=0):
    import torch

    from evaluate import generate
    from models import Generator

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)
    cols = [("Paper head (as published)", collapsed_runs), ("With LayerNorm (this work)", runs)]
    cols = [c for c in cols if c[1]]
    strip_aspect = (n * 128 + (n - 1) * 4) / 128
    fig_w = W["col2"]
    strip_w = (fig_w - 0.75) / len(cols) - 0.12
    fig, axes = plt.subplots(len(ARMS), len(cols), figsize=(fig_w, len(ARMS) * (strip_w / strip_aspect + 0.07) + 0.3),
                             squeeze=False, gridspec_kw={"wspace": 0.05, "hspace": 0.07})
    for j, (title, rs) in enumerate(cols):
        pick = {a: d for a, s, d in rs if s == seed}
        for i, arm in enumerate(ARMS):
            ax = axes[i][j]
            ax.axis("off")
            if arm not in pick:
                continue
            G = Generator().to(dev)
            G.load_state_dict(torch.load(os.path.join(pick[arm], "G.pt"), map_location=dev))
            ax.imshow(_strip(list(generate(G.eval(), n, 4242, dev))))
            if i == 0:
                ax.set_title(title, fontsize=8.5, pad=4)
            if j == 0:
                ax.text(-0.02, 0.5, LABEL[arm], transform=ax.transAxes, ha="right", va="center", fontsize=8,
                        fontweight="bold", color=COLOR[arm])
    fig.subplots_adjust(left=0.1, right=0.995, top=0.93, bottom=0.01)
    save(fig, out, "fig4_samples")


# ================================================================ fig 5: own vs unseen
XPAD = 0.012  # gap between the AUC axis end (1.0) and the delta column in fig 5


def fig_own_vs_unseen(df, out):
    fig, ax = plt.subplots(figsize=(W["col1"], 2.35))
    ys = {a: len(ARMS) - 1 - i for i, a in enumerate(ARMS)}
    for arm in ARMS:
        own = df[(df.arm == arm) & (df.protocol == "own")].set_index("seed").auc
        uns = df[(df.arm == arm) & (df.protocol == "shared_others")].set_index("seed").auc
        seeds = own.index.intersection(uns.index)
        if not len(seeds):
            continue
        y, mo, mu = ys[arm], own[seeds].mean(), uns[seeds].mean()
        rng = np.random.default_rng(ARMS.index(arm))
        jit = rng.uniform(-0.13, 0.13, len(seeds))
        ax.scatter(own[seeds], y + 0.18 + jit * 0.5, s=7, facecolor="white", edgecolor=COLOR[arm], lw=0.5, zorder=2)
        ax.scatter(uns[seeds], y - 0.18 + jit * 0.5, s=7, color=COLOR[arm], alpha=0.55, lw=0, zorder=2)
        if abs(mu - mo) > 0.008:  # no arrow stub when the two means coincide
            ax.annotate("", xy=(mu, y), xytext=(mo, y),
                        arrowprops=dict(arrowstyle="-|>", color=COLOR[arm], lw=1.4, mutation_scale=7), zorder=3)
        ax.scatter([mo], [y], s=34, facecolor="white", edgecolor=COLOR[arm], lw=1.3, zorder=4)
        ax.scatter([mu], [y], s=34, color=COLOR[arm], zorder=4)
        ax.text(1.0 + XPAD, y, f"{mu - mo:+.3f}".replace("-", "−"), ha="left", va="center", fontsize=7,
                color=COLOR[arm], fontweight="bold")
    ax.set_yticks(list(ys.values()), [LABEL[a] for a in ys])
    for t, a in zip(ax.get_yticklabels(), ys):
        t.set_color(COLOR[a])
        t.set_fontweight("bold")
    lo = max(0.5, df[df.protocol.isin(["own", "shared_others"])].auc.min() - 0.03)
    ax.set_xlim(lo, 1.0 + XPAD + 0.09 * (1.0 - lo))
    ax.spines["bottom"].set_bounds(lo, 1.0)
    ax.set_xticks([t for t in ax.get_xticks() if lo <= t <= 1.0])
    ax.text(1.0 + XPAD, len(ARMS) - 0.55, "$\\Delta$AUC", ha="left", va="bottom", fontsize=7)
    ax.set_ylim(-0.6, len(ARMS) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("ROC-AUC")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec="k", ms=4.5, label="Own generator (paper's protocol)"),
                       Line2D([], [], marker="o", ls="", color="k", ms=4.5, label="Unseen generators (primary endpoint)")],
              loc="upper center", bbox_to_anchor=(0.45, 1.22), ncol=1, handletextpad=0.3)
    save(fig, out, "fig5_own_vs_unseen")


# ================================================================ fig 6: cross-generator
def cross_auc(runs, cache, n=1500):
    names = [f"{a}_s{s}" for a, s, _ in runs]
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if list(z["names"]) == names:
            return names, z["M"]
    import torch
    from sklearn.metrics import roc_auc_score

    from evaluate import generate, scores
    from models import Discriminator, Generator

    print("  computing cross-generator AUC matrix (loads every model once)...")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)
    real = np.load(os.path.join(HERE, "data", "test_real.npy"))[:n]
    fakes = []
    for _, _, d in runs:
        G = Generator().to(dev)
        G.load_state_dict(torch.load(os.path.join(d, "G.pt"), map_location=dev))
        fakes.append(generate(G.eval(), n, 777, dev))
    y = np.r_[np.ones(n), np.zeros(n)]
    M = np.zeros((len(runs), len(runs)))
    for i, (arm, _, d) in enumerate(runs):
        D = Discriminator(arm, head_norm=head_norm_of(d)).to(dev)
        D.load_state_dict(torch.load(os.path.join(d, "D.pt"), map_location=dev))
        D.eval()
        sr = scores(D, real, dev)
        for j in range(len(runs)):
            M[i, j] = roc_auc_score(y, np.r_[sr, scores(D, fakes[j], dev)])
    np.savez(cache, names=np.array(names), M=M)
    return names, M


def fig_cross(names, M, out):
    arms = [n.rsplit("_s", 1)[0] for n in names]
    present = [a for a in ARMS if a in arms]
    idx = {a: [i for i, x in enumerate(arms) if x == a] for a in present}
    off = ~np.eye(len(names), dtype=bool)
    A = np.array([[np.mean([M[i, j] for i in idx[r] for j in idx[c] if i != j]) for c in present] for r in present])

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(W["col2"], 2.55), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.42})
    im = ax.imshow(A, cmap="YlGnBu", vmin=max(0.5, A.min() - 0.05), vmax=1.0)
    for r in range(len(present)):
        for c in range(len(present)):
            v = A[r, c]
            ax.text(c, r, f"{v:.3f}", ha="center", va="center", fontsize=7,
                    color="white" if v > (A.min() + 1.0) / 2 + 0.03 else "black")
    ax.set_xticks(range(len(present)), [LABEL[a] for a in present], rotation=30, ha="right")
    ax.set_yticks(range(len(present)), [LABEL[a] for a in present])
    ax.set_xlabel("Generator (fakes from)")
    ax.set_ylabel("Discriminator (detector)")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Mean ROC-AUC", fontsize=7)
    cb.outline.set_linewidth(0.4)
    panel(ax, "a", x=-0.42)

    # (b) detectability of each arm's generators = mean AUC that all OTHER discriminators reach on them
    for k, a in enumerate(present):
        vals = np.array([M[off[:, j], j].mean() for j in idx[a]])
        lo, hi = ci95(vals)
        bx.bar(k, vals.mean(), color=LIGHT[a], edgecolor=COLOR[a], lw=0.8, width=0.62)
        bx.errorbar(k, vals.mean(), yerr=[[vals.mean() - lo], [hi - vals.mean()]], color="k", capsize=2.5, lw=0.7)
        bx.scatter(k + np.linspace(-0.15, 0.15, len(vals)), vals, s=9, color=COLOR[a], zorder=3, lw=0)
        bx.text(k, max(hi, vals.max()) + 0.01, f"{vals.mean():.3f}", ha="center", va="bottom", fontsize=6.8,
                fontweight="bold", color=COLOR[a])
    bx.set_xticks(range(len(present)), [LABEL[a] for a in present])
    bx.set_ylim(max(0.5, M[off].min() - 0.05), 1.05)
    bx.set_ylabel("AUC of other detectors on its fakes")
    bx.set_title("Higher = easier fakes (weaker generator)", fontsize=7.5, color="#404040")
    bx.grid(axis="x", visible=False)
    panel(bx, "b", x=-0.2)
    save(fig, out, "fig6_cross_generator")


def fig_cross_full(names, M, out):
    arms = [n.rsplit("_s", 1)[0] for n in names]
    k = len(names)
    fig, ax = plt.subplots(figsize=(W["col1"], W["col1"] * 0.92))
    im = ax.imshow(M, cmap="YlGnBu", vmin=max(0.5, M.min()), vmax=1.0)
    bounds = [i for i in range(1, k) if arms[i] != arms[i - 1]]
    for b in bounds:
        ax.axhline(b - 0.5, color="white", lw=1.2)
        ax.axvline(b - 0.5, color="white", lw=1.2)
    present = [a for a in ARMS if a in arms]
    centers = [np.mean([i for i in range(k) if arms[i] == a]) for a in present]
    ax.set_xticks(centers, [LABEL[a] for a in present], rotation=30, ha="right")
    ax.set_yticks(centers, [LABEL[a] for a in present])
    ax.set_xlabel("Generator (one column per seed)")
    ax.set_ylabel("Discriminator (one row per seed)")
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("ROC-AUC", fontsize=7)
    cb.outline.set_linewidth(0.4)
    save(fig, out, "figS1_cross_full")


# ================================================================ fig 7: ROC
def fig_roc(runs, out):
    from sklearn.metrics import roc_curve

    grid = np.r_[0, np.logspace(-4, 0, 400)]
    curves = {}
    for arm in ARMS:
        tprs, aucs = [], []
        for a, s, d in runs:
            f = os.path.join(d, "scores.npz")
            if a != arm or not os.path.exists(f):
                continue
            z = np.load(f)
            fake = z["pool"][~z["pool_is_own"]]
            y = np.r_[np.ones(len(z["real"])), np.zeros(len(fake))]
            fpr, tpr, _ = roc_curve(y, np.r_[z["real"], fake])
            tprs.append(np.interp(grid, fpr, tpr))
            aucs.append(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))
        if tprs:
            curves[arm] = (np.array(tprs), np.array(aucs))
    if not curves:
        print("  skipped fig7_roc: no scores.npz yet (run evaluate.py)")
        return
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(W["col2"], 2.5), gridspec_kw={"wspace": 0.28})
    for arm, (t, aucs) in curves.items():
        m, sd = t.mean(0), t.std(0)
        lab = f"{LABEL[arm]}  AUC {aucs.mean():.3f} $\\pm$ {aucs.std(ddof=1) if len(aucs) > 1 else 0:.3f}"
        for a_ in (ax, bx):
            a_.plot(grid, m, color=COLOR[arm], lw=1.3, label=lab)
            a_.fill_between(grid, np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1), color=COLOR[arm], alpha=0.14, lw=0)
    ax.plot([0, 1], [0, 1], color="#9A9A9A", lw=0.6, ls="--")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right", handlelength=1.4)
    panel(ax, "a", x=-0.16)
    bx.set_xscale("log")
    bx.set_xlim(1e-3, 1)
    bx.set_ylim(0, 1.01)
    bx.set_xlabel("False positive rate (log scale)")
    bx.set_title("Low false-positive regime", fontsize=7.5, color="#404040")
    panel(bx, "b", x=-0.12)
    save(fig, out, "fig7_roc")


# ================================================================ fig 8: seeds
def fig_seeds(df, out):
    # shared_all is near-identical to shared_others (it differs by ~1/40 of the pool), so it is shown only
    # when there is no external protocol to make room for
    protos = [p for p in PROTO if p in set(df.protocol)]
    if "external" in protos:
        protos = [p for p in protos if p != "shared_all"]
    fig, axes = plt.subplots(1, len(protos), figsize=(W["col2"], 2.45), squeeze=False, gridspec_kw={"wspace": 0.3})
    rng = np.random.default_rng(0)
    for k, (ax, p) in enumerate(zip(axes[0], protos)):
        for i, arm in enumerate(ARMS):
            x = df[(df.arm == arm) & (df.protocol == p)].auc.values
            if not len(x):
                continue
            if len(x) >= 5:
                bp = ax.boxplot([x], positions=[i], widths=0.5, patch_artist=True, showfliers=False,
                                medianprops=dict(color=COLOR[arm], lw=1), whiskerprops=dict(lw=0.6),
                                capprops=dict(lw=0.6), boxprops=dict(lw=0.6))
                bp["boxes"][0].set(facecolor=LIGHT[arm], edgecolor=COLOR[arm])
            ax.scatter(i + rng.uniform(-0.14, 0.14, len(x)), x, s=9, color=COLOR[arm], alpha=0.85, lw=0, zorder=3)
            lo, hi = ci95(x)
            ax.errorbar(i + 0.36, x.mean(), yerr=[[x.mean() - lo], [hi - x.mean()]], fmt="D", color="k", ms=3,
                        capsize=2, lw=0.7, zorder=4)
        ax.set_xticks(range(len(ARMS)), [LABEL[a] for a in ARMS], rotation=30, ha="right")
        ax.set_xlim(-0.6, len(ARMS) - 0.3)
        ax.set_title("External, zero-shot\n(FFHQ vs StyleGAN)" if p == "external" else PROTO[p] + "\n",
                     linespacing=1.1)
        if p == "external":
            lo_, hi_ = ax.get_ylim()
            ax.set_ylim(lo_, max(hi_, 0.53))
            ax.axhline(0.5, color="#8B1A1A", lw=0.8, ls="--", zorder=1)
            ax.text(len(ARMS) - 0.35, 0.503, "chance", ha="right", va="bottom", fontsize=6.5, color="#8B1A1A")
        ax.grid(axis="x", visible=False)
        panel(ax, "abcd"[k], x=-0.2, y=1.12)
    axes[0][0].set_ylabel("ROC-AUC")
    n = df.groupby(["arm", "protocol"]).size().max()
    fig.text(0.5, -0.07, f"Dots: individual seeds (n = {n} per arm). Diamond and bar: mean and 95% CI.",
             ha="center", fontsize=6.8, color="#404040")
    save(fig, out, "fig8_seeds")


# ================================================================ tables
def tables(df, tests_csv, out):
    present = [q for q in PROTO if q in set(df.protocol)]
    lines = ["\\begin{tabular}{l" + "c" * len(present) + "}", "\\toprule",
             "Arm & " + " & ".join(PROTO[p] for p in present) + " \\\\", "\\midrule"]
    # no "best" is marked for the external protocol: every arm is below chance there
    best = {p: df[df.protocol == p].groupby("arm").auc.mean().idxmax() for p in present if p != "external"}
    for arm in ARMS:
        cells = []
        for p in [q for q in PROTO if q in set(df.protocol)]:
            x = df[(df.arm == arm) & (df.protocol == p)].auc
            if not len(x):
                cells.append("--")
                continue
            c = f"{x.mean():.3f} $\\pm$ {x.std(ddof=1):.3f}" if len(x) > 1 else f"{x.mean():.3f}"
            cells.append(f"\\textbf{{{c}}}" if best.get(p) == arm else c)
        lines.append(f"{LABEL[arm]} & " + " & ".join(cells) + " \\\\")
    n = df.groupby(["arm", "protocol"]).size().max()
    lines += ["\\bottomrule", "\\end{tabular}",
              f"% ROC-AUC, mean $\\pm$ SD over {n} seeds; best per protocol in bold (none for External: all arms are "
              "below chance). Requires \\usepackage{booktabs}."]
    open(os.path.join(out, "table_auc.tex"), "w", encoding="utf-8").write("\n".join(lines))
    print("  wrote table_auc.tex")
    if not os.path.exists(tests_csv):
        return
    t = pd.read_csv(tests_csv)
    t = t[(t.metric == "auc") & t.protocol.isin(["own", "shared_others", "external"])]
    t = t.assign(_o=t.protocol.map({"own": 0, "shared_others": 1, "external": 2})).sort_values("_o", kind="stable")
    lines = ["\\begin{tabular}{llccc}", "\\toprule",
             "Protocol & Comparison & $\\Delta$AUC [95\\% CI] & Wins & $p_\\mathrm{Holm}$ \\\\", "\\midrule"]
    for _, r in t.iterrows():
        lines.append(f"{PROTO[r.protocol]} & {LABEL[r.A]} vs {LABEL[r.B]} & "
                     f"{r.mean_diff_A_minus_B:+.3f} [{r.boot_ci_lo:+.3f}, {r.boot_ci_hi:+.3f}] & "
                     f"{int(r.A_wins)}/{int(r.n_pairs)} & {r.wilcoxon_p_holm:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}",
              "% Paired over seeds; bootstrap CI of the mean difference; Wilcoxon signed-rank, Holm-corrected."]
    open(os.path.join(out, "table_tests.tex"), "w", encoding="utf-8").write("\n".join(lines))
    print("  wrote table_tests.tex")


# ================================================================ fig 9: why the external test fails
def fig_external_diag(csv, out):
    """Mean D(x) per image source (from diagnose_external.py). Shows that StyleGAN fakes are scored
    as 'real' as genuine photos, i.e. the detectors learned DCGAN artefacts, not fakeness."""
    if not os.path.exists(csv):
        return
    d = pd.read_csv(csv)
    srcs = [("mean_celeba_real", "CelebA-HQ\nreal"), ("mean_ffhq_real", "FFHQ\nreal"),
            ("mean_stylegan_fake", "StyleGAN\nfake"), ("mean_dcgan_fake_pool", "DCGAN\nfake")]
    fig, ax = plt.subplots(figsize=(W["col1"], 2.3))
    ax.axvspan(-0.5, 1.5, color="#E8F1E4", lw=0, zorder=0)
    ax.axvspan(1.5, 3.5, color="#F7E6E6", lw=0, zorder=0)
    ax.text(0.5, 1.035, "real photos", ha="center", fontsize=6.8, color="#1B5E20")
    ax.text(2.5, 1.035, "generated", ha="center", fontsize=6.8, color="#8B1A1A")
    off = np.linspace(-0.27, 0.27, len(ARMS))
    for i, arm in enumerate(ARMS):
        g = d[d.arm == arm]
        if g.empty:
            continue
        for j, (col, _) in enumerate(srcs):
            x = g[col].values
            lo, hi = ci95(x)
            ax.errorbar(j + off[i], x.mean(), yerr=[[x.mean() - lo], [hi - x.mean()]], fmt="o", ms=3.6,
                        color=COLOR[arm], capsize=1.8, lw=0.8, zorder=3, label=LABEL[arm] if j == 0 else None)
    ax.axhline(0.5, color="#555555", lw=0.7, ls="--", zorder=1)
    ax.text(-0.45, 0.485, "decision threshold", ha="left", va="top", fontsize=6.2, color="#555555")
    ax.set_xticks(range(len(srcs)), [s[1] for s in srcs])
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Mean $D(x)$  (1 = judged real)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", ncol=2, fontsize=6.3, frameon=True, framealpha=0.95, edgecolor="none",
              handletextpad=0.2, columnspacing=0.8)
    save(fig, out, "fig9_external_diagnosis")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_ln", help="runs with the LayerNorm head (the study)")
    ap.add_argument("--collapsed", default="runs", help="runs with the paper's head, for figs 3-4 ('' to skip)")
    ap.add_argument("--results", default="results.csv")
    ap.add_argument("--tests", default="stats_tests.csv")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--style", default="both", choices=["both", "ieee", "elsevier", "springer"])
    ap.add_argument("--skip-models", action="store_true", help="skip figs that load models (4, 6, S1)")
    a = ap.parse_args()

    df = pd.read_csv(a.results)
    keep = set(zip(df.arm, df.seed))
    runs = runs_in(a.runs, keep)
    collapsed = [r for r in runs_in(a.collapsed) if head_norm_of(r[2]) == "none"] if a.collapsed else []
    print(f"{len(runs)} study runs, {len(collapsed)} paper-head runs, {len(df)} result rows")
    names = M = None
    if not a.skip_models and runs:
        names, M = cross_auc(runs, os.path.join(a.runs, "cross_auc.npz"))

    for style in (["ieee", "elsevier"] if a.style == "both" else [a.style]):
        W.update(STYLES[style])
        if style == "springer":
            plt.rcParams.update(SANS)
            BOXSCALE[0] = 0.84
        out = os.path.join(a.out, style)
        os.makedirs(out, exist_ok=True)
        print(f"[{style}] -> {out}")
        fig_architecture(out)
        fig_circuit(out)
        fig_collapse(collapsed, runs, out)
        fig_own_vs_unseen(df, out)
        fig_roc(runs, out)
        fig_seeds(df, out)
        fig_external_diag("external_diagnosis.csv", out)
        tables(df, a.tests, out)
        if names is not None:
            fig_cross(names, M, out)
            fig_cross_full(names, M, out)
            fig_samples(collapsed, runs, out)
    print("Done:", os.path.abspath(a.out))


if __name__ == "__main__":
    main()

