"""Run the synthetic experiments reported in the README and write CSV results.

    python experiments/run_experiments.py --workers 6

Install the pinned versions in ``experiments/requirements.txt`` first; the README
explains why exact values depend on them. ``--out`` writes to another folder, so a
new run can be compared with the published one by ``summarize_results.py``.

Everything here uses artificial data. The methods within a (scenario, seed) pair
share the scenario, and local search gets exactly the GA's evaluation count.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from execution_allocation import (
    GAConfig,
    fitness,
    local_search,
    pro_rata_allocation,
    run_ga,
    tick_lower_bound,
)
from execution_allocation.data import PRICE_PROFILES, SYNTHETIC_TICK, synthetic_scenario

RESULTS = Path(__file__).resolve().parents[1] / "results"
SIZES = (20, 100, 300, 1000)
SCENARIOS = {
    i: (size, profile)
    for i, (size, profile) in enumerate(((s, p) for s in SIZES for p in PRICE_PROFILES), start=1)
}
SEEDS = range(5)
VARIANTS = {
    "guided crossover only": GAConfig(guided_crossover_probability=1.0),
    "2x2 crossover only": GAConfig(guided_crossover_probability=0.0),
    "unguided mutation": GAConfig(mutation_samples=1, mutation_top_n=1),
    "population 25, 400 generations": GAConfig(population_size=25, generations=400),
}
VARIANT_SCENARIOS = (4, 5, 6)  # the three 100-execution scenarios


def run(task: tuple[int, int, str]) -> tuple[list[dict], list[dict]]:
    scenario_id, seed, variant = task
    size, profile = SCENARIOS[scenario_id]
    scenario = synthetic_scenario(size, profile, scenario_id)
    base = {"scenario_id": scenario_id, "executions": size, "profile": profile, "seed": seed}

    start = time.perf_counter()
    result = run_ga(scenario, VARIANTS.get(variant), seed)
    seconds = time.perf_counter() - start

    def row(method: str, value: float, evaluations: int, elapsed: float) -> dict:
        return {
            **base,
            "method": method,
            "fitness": value,
            "evaluations": evaluations,
            "seconds": round(elapsed, 3),
        }

    if variant != "default":
        return [row(variant, result.fitness, result.evaluations, seconds)], []

    rows = [row("genetic algorithm", result.fitness, result.evaluations, seconds)]
    start = time.perf_counter()
    pro_rata = pro_rata_allocation(scenario)
    elapsed = time.perf_counter() - start
    rows.append(row("pro-rata rounding", fitness(pro_rata, scenario), 1, elapsed))
    for name, origin in (("random start", None), ("pro-rata start", pro_rata)):
        start = time.perf_counter()
        _, value = local_search(scenario, result.evaluations, seed, origin)
        elapsed = time.perf_counter() - start
        rows.append(row(f"local search ({name})", value, result.evaluations, elapsed))
    rows.append(
        row("tick lower bound", tick_lower_bound(scenario, SYNTHETIC_TICK), 0, float("nan"))
    )
    return rows, [{**base, **point} for point in result.history]


def environment(workers: int, minutes: float) -> dict:
    """Everything that can affect the exact numbers, with nothing that identifies the user."""
    packages = ("fund-execution-allocation-ga", "numpy", "pandas")
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    return {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "processor": platform.processor(),
        "packages": {name: version(name) for name in packages},
        "blas": {key: blas.get(key) for key in ("name", "version")},
        "algorithm_seeds": list(SEEDS),
        "scenario_ids": list(SCENARIOS),
        "workers": workers,
        "minutes": round(minutes, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()

    tasks = [(i, seed, "default") for i in SCENARIOS for seed in SEEDS]
    tasks += [(i, seed, name) for name in VARIANTS for i in VARIANT_SCENARIOS for seed in SEEDS]
    rows: list[dict] = []
    history: list[dict] = []
    start = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for done, (new_rows, new_history) in enumerate(pool.map(run, tasks), start=1):
            rows += new_rows
            history += new_history
            print(f"{done}/{len(tasks)}", flush=True)

    minutes = (time.perf_counter() - start) / 60
    args.out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    is_variant = frame["method"].isin(VARIANTS)
    tables = {
        "comparison": frame[~is_variant],
        "variants": frame[is_variant],
        "convergence": pd.DataFrame(history),
    }
    for name, table in tables.items():
        table.to_csv(args.out / f"{name}.csv", index=False, lineterminator="\n")
    manifest = json.dumps(environment(args.workers, minutes), indent=2) + "\n"
    (args.out / "environment.json").write_text(manifest, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
