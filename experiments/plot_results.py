"""Draw the result figures from the CSV files in ``results/`` or another folder.

python experiments/plot_results.py [folder]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
INK, MUTED, GRID = "#23272e", "#5c626b", "#e5e6e8"
# Checked for contrast and for the common forms of colour blindness.
METHODS = {
    "genetic algorithm": "#a51d2d",
    "local search (random start)": "#2d6ea3",
    "local search (pro-rata start)": "#b57a00",
}
SIZE_COLORS = ["#d9848c", "#bd3b4a", "#7f1725", "#23272e"]  # light to dark: small to large
SIZE_STYLES = ["-", (0, (5, 1.5)), "-", (0, (6, 1.5, 1.5, 1.5))]
MARKERS = ["o", "s", "D"]
DPI = 200

plt.rcParams.update(
    {
        "font.size": 12.5,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": INK,
        "axes.titlesize": 13.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "legend.labelcolor": INK,
        "legend.fontsize": 12,
    }
)


def save(figure: plt.Figure, path: Path) -> None:
    figure.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)


def plot_convergence(history: pd.DataFrame, path: Path, figsize=(8, 6.6)) -> None:
    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=figsize, sharex=True, height_ratios=[2, 1], layout="constrained"
    )
    sizes = zip(SIZE_COLORS, SIZE_STYLES, history.groupby("executions"), strict=True)
    for color, style, (size, group) in sizes:
        line = {"color": color, "ls": style, "lw": 2.4}
        by_generation = group.groupby("generation")
        best = by_generation["best_fitness"].quantile([0.25, 0.5, 0.75]).unstack()
        top.plot(best.index, best[0.5], **line, label=f"{size:,} executions")
        top.fill_between(best.index, best[0.25], best[0.75], color=color, alpha=0.12, lw=0)
        bottom.plot(by_generation["diversity"].median(), **line)
    top.set(yscale="log", ylabel="Currency per share (log)")
    top.set_title("GA best fitness: median and middle 50% of 15 runs")
    top.legend(handlelength=3)
    bottom.set(xlabel="Generation", ylabel="Share of cells", ylim=(0, 1))
    bottom.set_title("Diversity: median share of cells unlike the best")
    save(figure, path)


def plot_comparison(comparison: pd.DataFrame, path: Path, figsize=(8, 5.6)) -> None:
    # Each order has its own lower bound, so runs are comparable only relative to it.
    order_run = ["scenario_id", "seed"]
    bounds = comparison[comparison["method"] == "tick lower bound"].set_index(order_run)["fitness"]
    comparison = comparison.join(bounds.rename("bound"), on=order_run)
    comparison["ratio"] = comparison["fitness"] / comparison["bound"]
    sizes = sorted(comparison["executions"].unique())
    figure, axis = plt.subplots(figsize=figsize, layout="constrained")
    rng = np.random.default_rng(0)  # horizontal jitter only
    for index, (method, color) in enumerate(METHODS.items()):
        for position, size in enumerate(sizes):
            chosen = (comparison["method"] == method) & (comparison["executions"] == size)
            values = comparison.loc[chosen, "ratio"]
            x = position + (index - 1) * 0.26
            axis.scatter(
                x + rng.uniform(-0.07, 0.07, len(values)),
                values,
                s=36,
                marker=MARKERS[index],
                color=color,
                alpha=0.65,
                edgecolor="#ffffff",
                linewidth=0.6,
                label=method if position == 0 else None,
            )
            axis.hlines(
                values.median(),
                x - 0.11,
                x + 0.11,
                color=INK,
                lw=2.4,
                zorder=3,
                label="median of 15 runs" if index + position == 0 else None,
            )
    axis.axhline(1, color=MUTED, lw=1.4, ls="--", label="theoretical lower bound", zorder=1)
    axis.set(yscale="log", ylabel="Fitness / lower bound (log)", xlabel="Executions in the order")
    axis.set_yticks([1, 1.5, 2, 3, 5, 10, 20, 30], ["1", "1.5", "2", "3", "5", "10", "20", "30"])
    axis.minorticks_off()
    axis.set_xticks(range(len(sizes)), [f"{size:,}" for size in sizes])
    axis.grid(axis="x", visible=False)
    axis.set_title("Distance to the lower bound, equal evaluation budgets")
    figure.legend(loc="outside lower center", ncols=2)
    save(figure, path)


def plot_runtime(comparison: pd.DataFrame, path: Path, figsize=(8, 5)) -> None:
    figure, axis = plt.subplots(figsize=figsize, layout="constrained")
    for index, (method, color) in enumerate(METHODS.items()):
        runs = comparison[comparison["method"] == method]
        medians = runs.groupby("executions")["seconds"].median()
        shifted = runs["executions"] * 1.05 ** (index - 1)  # keep the methods apart
        axis.scatter(
            shifted, runs["seconds"], s=20, marker=MARKERS[index], color=color, alpha=0.3, lw=0
        )
        axis.plot(
            medians.index * 1.05 ** (index - 1),
            medians,
            color=color,
            marker=MARKERS[index],
            lw=2.2,
            ms=7,
            label=f"{method}, median",
        )
    sizes = sorted(comparison["executions"].unique())
    axis.set(xscale="log", ylabel="Seconds per run", xlabel="Executions in the order (log)")
    axis.set_ylim(bottom=0)
    axis.set_xticks(sizes, [f"{size:,}" for size in sizes])
    axis.minorticks_off()
    axis.set_title("Observed run time (approximate: runs shared the machine)")
    figure.legend(loc="outside lower center", ncols=1)
    save(figure, path)


def main() -> None:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS
    comparison = pd.read_csv(folder / "comparison.csv")
    plot_convergence(pd.read_csv(folder / "convergence.csv"), folder / "convergence.png")
    plot_comparison(comparison, folder / "comparison.png")
    plot_runtime(comparison, folder / "runtime.png")


if __name__ == "__main__":
    main()
