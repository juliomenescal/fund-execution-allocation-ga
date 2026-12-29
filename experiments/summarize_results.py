"""Print the README result tables from the CSV files, or compare two result folders.

python experiments/summarize_results.py
python experiments/summarize_results.py my-run --compare results
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
TIE = 1e-12  # currency per share; smaller differences are floating-point noise
GA, BOUND = "genetic algorithm", "tick lower bound"
RANDOM, PRO_RATA = "local search (random start)", "local search (pro-rata start)"
LABELS = {
    "pro-rata rounding": "Pro-rata rounding",
    RANDOM: "Local search, random start",
    PRO_RATA: "Local search, pro-rata start",
    GA: "Genetic algorithm",
    BOUND: "Lower bound",
}
VARIANTS = {
    GA: "Default (90% guided cycles, 10% 2×2)",
    "guided crossover only": "Guided crossover only",
    "2x2 crossover only": "2×2 crossover only",
    "population 25, 400 generations": "Population 25, 400 generations",
    "unguided mutation": "Unguided mutation",
}


def number(value: float) -> str:
    mantissa, exponent = f"{value:.2e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def paired(comparison: pd.DataFrame, column: str) -> pd.DataFrame:
    """One row per (order, seed) and one column per method."""
    return comparison.pivot(
        index=["executions", "scenario_id", "seed"], columns="method", values=column
    )


def tables(folder: Path) -> list[list[str]]:
    """The three README tables, each a list of Markdown rows without the header."""
    comparison = pd.read_csv(folder / "comparison.csv")
    runs = paired(comparison, "fitness")
    medians = runs.groupby("executions").median()
    fitness_rows = [
        f"| {label} | " + " | ".join(number(v) for v in medians[method]) + " |"
        for method, label in LABELS.items()
    ]
    duel_rows = []
    for method in (RANDOM, PRO_RATA):
        cells = []
        for _, gap in (runs[GA] - runs[method]).groupby("executions"):
            wins, losses = (gap < -TIE).sum(), (gap > TIE).sum()
            cells.append(f"{wins} / {len(gap) - wins - losses} / {losses}")
        duel_rows.append(f"| {LABELS[method]} | " + " | ".join(cells) + " |")

    default = comparison[(comparison["method"] == GA) & (comparison["executions"] == 100)]
    groups = pd.concat([default, pd.read_csv(folder / "variants.csv")]).groupby("method")
    variant_rows = [
        f"| {label} | {number(group['fitness'].median())} | {number(group['fitness'].max())} "
        f"| {group['evaluations'].median():,.0f} |"
        for method, label in VARIANTS.items()
        for group in [groups.get_group(method)]
    ]
    return [fitness_rows, duel_rows, variant_rows]


def headline(folder: Path) -> list[str]:
    comparison = pd.read_csv(folder / "comparison.csv")
    runs, seconds = paired(comparison, "fitness"), paired(comparison, "seconds")
    ratios = runs.div(runs[BOUND], axis=0).median()
    lines = [f"{LABELS[m]}: median ratio to the bound {ratios[m]:.2f}" for m in LABELS]
    for method in (RANDOM, PRO_RATA, GA):
        lines.append(
            f"{LABELS[method]}: {((runs[method] - runs[BOUND]) <= TIE).sum()} at the bound"
        )
    for method in (RANDOM, PRO_RATA):
        by_order = runs.groupby("scenario_id").median()
        better = (by_order[GA] < by_order[method] - TIE).sum()
        speed = (seconds[GA] / seconds[method]).groupby("executions").median().round(2).to_dict()
        faster = (seconds[GA] > seconds[method]).sum()
        lines.append(f"GA better than {LABELS[method]} in the median of {better}/12 orders")
        lines.append(f"GA time / {LABELS[method]} time: {speed}; GA slower in {faster}/60 pairs")
    lines.append(f"Median GA seconds: {seconds[GA].groupby('executions').median().to_dict()}")
    return lines


def compare(folder: Path, reference: Path) -> list[str]:
    """Count matching values, ignoring the ``seconds`` column."""
    lines = []
    for name in ("comparison", "variants", "convergence"):
        new, old = (pd.read_csv(path / f"{name}.csv") for path in (folder, reference))
        keys = [k for k in ("scenario_id", "seed", "method", "generation") if k in new]
        both = new.merge(old, on=keys, suffixes=("", "_ref"), validate="one_to_one")
        if not len(both) == len(new) == len(old):
            raise SystemExit(f"{name}.csv: the two folders do not contain the same runs")
        columns = [c for c in new if c not in {*keys, "seconds"}]
        left, right = both[columns], both[[f"{c}_ref" for c in columns]].set_axis(columns, axis=1)
        equal = left.eq(right) | (left.isna() & right.isna())
        lines.append(f"{name}.csv: {equal.all(axis=1).sum()}/{len(new)} rows identical")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=RESULTS)
    parser.add_argument("--compare", type=Path, metavar="REFERENCE")
    args = parser.parse_args()
    for rows in tables(args.folder):
        print("\n".join(rows), end="\n\n")
    print("\n".join(headline(args.folder)))
    if args.compare:
        print("\n" + "\n".join(compare(args.folder, args.compare)))


if __name__ == "__main__":
    main()
