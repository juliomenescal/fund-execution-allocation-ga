"""Simple reference methods used to put the GA results in context."""

from __future__ import annotations

import numpy as np

from .operators import cycle_mutation, random_allocation
from .problem import Scenario, assert_feasible, fitness, require_integer, validate_allocation


def pro_rata_allocation(scenario: Scenario) -> np.ndarray:
    """Split every execution proportionally to fund targets, rounded to whole shares.

    Without the integrality constraint the proportional split is optimal (every
    fund pays exactly the VWAP). Here shares are floored and each row's leftover
    goes to the largest fractional parts among funds still below target.
    """
    ideal = np.outer(scenario.quantities, scenario.targets) / scenario.targets.sum()
    allocation = np.floor(ideal + 1e-9).astype(np.int64)
    missing = scenario.targets - allocation.sum(axis=0)
    for i, leftover in enumerate(scenario.quantities - allocation.sum(axis=1)):
        priority = np.argsort(allocation[i] - ideal[i], kind="stable")
        while leftover > 0:
            for j in priority:
                if leftover > 0 and missing[j] > 0:
                    allocation[i, j] += 1
                    missing[j] -= 1
                    leftover -= 1
    return allocation


def local_search(
    scenario: Scenario,
    evaluations: int,
    seed: int = 42,
    start: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Hill climbing with the GA's unguided cycle mutation and a fixed budget.

    It starts from a random feasible allocation unless ``start`` is given. An
    infeasible ``start`` or a budget below one evaluation raises ``ValueError``.
    The result is always feasible and never worse than the starting point.
    """
    evaluations = require_integer(evaluations, "evaluations", 1)
    rng = np.random.default_rng([require_integer(seed, "seed", 0), scenario.scenario_id, 7])
    if start is None:
        current = random_allocation(scenario, rng)
    else:
        start = np.asarray(start)
        if start.dtype == object:  # let NumPy find the real type of plain Python numbers
            start = np.array(start.tolist())
        if start.dtype.kind not in "iuf":
            raise ValueError(f"start must be a matrix of numbers, got dtype {start.dtype}")
        failed = [name for name, ok in validate_allocation(start, scenario).items() if not ok]
        if failed:
            raise ValueError(f"start is not a feasible allocation, failed checks: {failed}")
        current = start.astype(np.int64)
    current_fitness = fitness(current, scenario)
    for _ in range(evaluations - 1):
        candidate = cycle_mutation(current, rng)
        candidate_fitness = fitness(candidate, scenario)
        if candidate_fitness <= current_fitness:
            current, current_fitness = candidate, candidate_fitness
    assert_feasible(current, scenario)
    return current, current_fitness
