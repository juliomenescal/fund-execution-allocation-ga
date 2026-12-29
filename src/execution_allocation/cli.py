"""Command line interface: ``generate`` synthetic inputs and ``solve`` scenarios."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from .data import (
    PRICE_PROFILES,
    SYNTHETIC_TARGETS,
    allocation_table,
    load_scenarios,
    synthetic_executions,
)
from .ga import GAConfig, GAResult, run_ga
from .problem import Scenario, average_prices, require_integer


def _solve(scenario: Scenario, config: GAConfig, seed: int) -> tuple[GAResult, float]:
    start = time.perf_counter()
    return run_ga(scenario, config, seed), time.perf_counter() - start


def generate(args: argparse.Namespace) -> None:
    require_integer(args.scenarios, "scenarios", 1)
    require_integer(args.seed, "seed", 0)
    frames = [
        synthetic_executions(
            args.executions, PRICE_PROFILES[(i - 1) % len(PRICE_PROFILES)], i, args.seed
        )
        for i in range(1, args.scenarios + 1)
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    pd.concat(frames).to_csv(args.out / "executions.csv", index=False)
    pd.DataFrame(SYNTHETIC_TARGETS.items(), columns=["fund", "quantity"]).to_csv(
        args.out / "funds.csv", index=False
    )
    print(f"Synthetic inputs written to {args.out}")


def solve(args: argparse.Namespace) -> None:
    fund_names, scenarios = load_scenarios(args.executions, args.funds, args.reference_decimals)
    config = GAConfig(population_size=args.population, generations=args.generations)
    allocations, summary = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = pool.map(partial(_solve, config=config, seed=args.seed), scenarios)
        for scenario, (result, seconds) in zip(scenarios, results, strict=True):
            deviations = np.abs(
                average_prices(result.allocation, scenario) - scenario.reference_price
            )
            allocations.append(allocation_table(result.allocation, scenario, fund_names))
            summary.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "executions": scenario.quantities.size,
                    "reference_price": scenario.reference_price,
                    "fitness": result.fitness,
                    "max_deviation": deviations.max(),
                    "best_generation": result.best_generation,
                    "seconds": round(seconds, 2),
                }
            )
            print(
                f"scenario {scenario.scenario_id}: fitness={result.fitness:.3e} "
                f"max_deviation={deviations.max():.3e} ({seconds:.1f}s)",
                flush=True,
            )
    args.out.mkdir(parents=True, exist_ok=True)
    pd.concat(allocations).to_csv(args.out / "allocations.csv", index=False)
    pd.DataFrame(summary).to_csv(args.out / "summary.csv", index=False)
    print(f"Results written to {args.out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="execution-allocation", description=__doc__)
    commands = parser.add_subparsers(required=True)

    gen = commands.add_parser("generate", help="write synthetic input files")
    gen.add_argument("--scenarios", type=int, default=3)
    gen.add_argument("--executions", type=int, default=40, help="executions per scenario")
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--out", type=Path, required=True)
    gen.set_defaults(run=generate)

    sol = commands.add_parser("solve", help="allocate every scenario in a file")
    sol.add_argument("--executions", type=Path, required=True)
    sol.add_argument("--funds", type=Path, required=True)
    sol.add_argument("--out", type=Path, required=True)
    sol.add_argument("--seed", type=int, default=42)
    sol.add_argument("--workers", type=int, default=1)
    sol.add_argument("--population", type=int, default=GAConfig.population_size)
    sol.add_argument("--generations", type=int, default=GAConfig.generations)
    sol.add_argument("--reference-decimals", type=int, help="round the reference VWAP")
    sol.set_defaults(run=solve)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
