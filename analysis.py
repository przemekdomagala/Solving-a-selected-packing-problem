"""Statistics + figures from results/*.csv -> results/*.csv|tex, figures/*.pdf"""
import itertools
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from packing.problem import decode, radius_from_distance

ROOT = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
METHODS = ["CMA-ES", "DE", "SA"]
COLORS = {"CMA-ES": "#257de0", "DE": "#f47230", "SA": "#00b894"}  # fixed categorical order
SUCCESS_GAP = 1e-4
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2,
})


def a12(x, y):
    """Vargha-Delaney A12: P(X < Y) + 0.5 P(X = Y); here X,Y are gaps (lower = better)."""
    x, y = np.asarray(x)[:, None], np.asarray(y)[None, :]
    return float(((x < y).sum() + 0.5 * (x == y).sum()) / (x.size * y.size))


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (len(p) - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def summary(runs):
    g = runs.groupby(["n", "method"])["gap"]
    s = pd.DataFrame({
        "median_gap": g.median(),
        "q1": g.quantile(0.25),
        "q3": g.quantile(0.75),
        "success_rate": g.apply(lambda v: (v < SUCCESS_GAP).mean()),
        "runs": g.size(),
    }).reset_index()
    s.to_csv(os.path.join(RES, "summary.csv"), index=False)
    piv = s.pivot(index="n", columns="method", values="median_gap")[METHODS]
    best = piv.idxmin(axis=1)
    lines = [r"\begin{tabular}{r" + "r" * len(METHODS) + "}", r"\toprule",
             "$N$ & " + " & ".join(METHODS) + r" \\", r"\midrule"]
    for n, row in piv.iterrows():
        cells = []
        for m in METHODS:
            c = f"{100 * row[m]:.2f}"
            cells.append(r"\textbf{" + c + "}" if best[n] == m else c)
        lines.append(f"{n} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(RES, "summary_table.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return s


def comparisons(runs):
    med = runs.groupby(["n", "method"])["gap"].median().unstack()
    across, per = [], []
    for a, b in itertools.combinations(METHODS, 2):
        diff = med[a] - med[b]
        wins_a, wins_b = int((diff < 0).sum()), int((diff > 0).sum())
        p_sign = stats.binomtest(wins_a, wins_a + wins_b, 0.5).pvalue if wins_a + wins_b else 1.0
        p_wil = stats.wilcoxon(med[a], med[b]).pvalue if (diff != 0).any() else 1.0
        across.append(dict(A=a, B=b, instances=len(diff), A_better=wins_a, B_better=wins_b,
                           p_sign=p_sign, p_wilcoxon=p_wil))
        for n in sorted(runs.n.unique()):
            x = runs[(runs.n == n) & (runs.method == a)].gap
            y = runs[(runs.n == n) & (runs.method == b)].gap
            p = stats.mannwhitneyu(x, y, alternative="two-sided").pvalue
            per.append(dict(A=a, B=b, n=n, p_mwu=p, A12=a12(x, y)))
    across, per = pd.DataFrame(across), pd.DataFrame(per)
    per["p_holm"] = holm(per.p_mwu.values)
    across.to_csv(os.path.join(RES, "stats_across_instances.csv"), index=False)
    per.to_csv(os.path.join(RES, "stats_per_instance.csv"), index=False)

    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             r"Pair (A vs B) & A better / B better & sign test $p$ & Wilcoxon $p$ \\", r"\midrule"]
    for _, r in across.iterrows():
        lines.append(f"{r.A} vs {r.B} & {r.A_better} / {r.B_better} & "
                     f"{r.p_sign:.3f} & {r.p_wilcoxon:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(RES, "stats_table.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return across, per


def fig_convergence(hist, ns=(10, 30)):
    fig, axes = plt.subplots(1, len(ns), figsize=(9, 3.2), sharey=False)
    for ax, n in zip(axes, ns):
        h = hist[hist.n == n]
        for m in METHODS:
            g = h[h.method == m].groupby("evals")["gap"]
            x = g.median().index / (2000 * n) * 100
            ax.fill_between(x, g.quantile(0.25).clip(lower=1e-7), g.quantile(0.75).clip(lower=1e-7),
                            color=COLORS[m], alpha=0.18, linewidth=0)
            ax.plot(x, g.median().clip(lower=1e-7), color=COLORS[m], label=m)
        ax.set_yscale("log")
        ax.set_title(f"N = {n}", color=INK, fontsize=10)
        ax.set_xlabel("budget used [%]")
    axes[0].set_ylabel("gap to best known (median, IQR)")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "convergence.pdf"))
    fig.savefig(os.path.join(FIG, "convergence.png"), dpi=200)
    plt.close(fig)


def fig_boxplots(runs):
    ns = sorted(runs.n.unique())
    fig, ax = plt.subplots(figsize=(9, 3.2))
    w = 0.25
    for k, m in enumerate(METHODS):
        data = [runs[(runs.n == n) & (runs.method == m)].gap.clip(lower=1e-7) for n in ns]
        pos = np.arange(len(ns)) + (k - 1) * w
        bp = ax.boxplot(data, positions=pos, widths=w * 0.85, patch_artist=True,
                        showfliers=True, flierprops=dict(markersize=3, markeredgecolor=COLORS[m]),
                        medianprops=dict(color=INK, linewidth=1.2))
        for b in bp["boxes"]:
            b.set(facecolor=COLORS[m], edgecolor="white", alpha=0.85)
        for part in ("whiskers", "caps"):
            for l in bp[part]:
                l.set(color=COLORS[m], linewidth=1)
        ax.plot([], [], color=COLORS[m], linewidth=6, label=m)
    ax.set_xticks(range(len(ns)), [f"N={n}" for n in ns])
    ax.set_yscale("log")
    ax.set_ylabel("final gap to best known")
    ax.legend(ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "boxplots.pdf"))
    fig.savefig(os.path.join(FIG, "boxplots.png"), dpi=200)
    plt.close(fig)


def draw_packing(ax, x, n, color, title):
    pts = decode(np.array(x), n)
    d = float(np.min([np.linalg.norm(pts[i] - pts[j]) for i in range(n) for j in range(i + 1, n)]))
    r = radius_from_distance(d)
    # circles of radius r in the unit square: centres = r + (1 - 2r) * p
    c = r + (1 - 2 * r) * pts
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor=INK, linewidth=1))
    for (cx, cy) in c:
        ax.add_patch(plt.Circle((cx, cy), r, facecolor=color, edgecolor="white", alpha=0.85, linewidth=1))
    ax.set_xlim(-0.02, 1.02), ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal"), ax.axis("off")
    ax.set_title(title, fontsize=9, color=INK)


def fig_packings(runs, n=10):
    fig, axes = plt.subplots(1, len(METHODS), figsize=(9, 3.2))
    for ax, m in zip(axes, METHODS):
        r = runs[(runs.n == n) & (runs.method == m)].sort_values("gap").iloc[0]
        x = np.array([float(v) for v in r.best_x.split()])
        draw_packing(ax, x, n, COLORS[m], f"{m}: best of {int((runs.method == m).sum() / runs.n.nunique())} runs\n"
                                          f"d = {r.best_d:.5f}, gap = {100 * r.gap:.3f}%")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"packings_n{n}.pdf"))
    fig.savefig(os.path.join(FIG, f"packings_n{n}.png"), dpi=200)
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    runs = pd.read_csv(os.path.join(RES, "runs.csv"))
    hist = pd.read_csv(os.path.join(RES, "history.csv"))
    s = summary(runs)
    across, per = comparisons(runs)
    fig_convergence(hist)
    fig_boxplots(runs)
    for n in (10, 20):
        fig_packings(runs, n)
    # copy figures/tables next to the slides so presentation/ compiles on its own (e.g. Overleaf)
    import shutil
    gen = os.path.join(ROOT, "presentation", "generated")
    os.makedirs(gen, exist_ok=True)
    for f in os.listdir(FIG):
        if f.endswith(".pdf"):
            shutil.copy(os.path.join(FIG, f), gen)
    for f in ("summary_table.tex", "stats_table.tex"):
        shutil.copy(os.path.join(RES, f), gen)
    pd.set_option("display.width", 160)
    print(s.pivot(index="n", columns="method", values="median_gap")[METHODS])
    print(s.pivot(index="n", columns="method", values="success_rate")[METHODS])
    print(across)
    print(per)


if __name__ == "__main__":
    main()
