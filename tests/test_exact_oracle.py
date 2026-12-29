"""Checks against exact optima. They cover tiny instances only.

The GA and the local search are heuristics. The tests require feasible results that
are never better than the true optimum; reaching the optimum is not a requirement.
"""

from fractions import Fraction

import numpy as np
import pytest
from exact_oracle import exact_objective, feasible_matrices

from execution_allocation import (
    GAConfig,
    build_scenario,
    fitness,
    local_search,
    pro_rata_allocation,
    run_ga,
    tick_lower_bound,
)

SMALL = GAConfig(population_size=10, generations=8)


def tiny_instance(case):
    """Quantities, prices in cents and targets of a reproducible tiny order."""
    rng = np.random.default_rng([2024, case])
    n, m = [(2, 2), (3, 2), (2, 3), (3, 3), (4, 3)][case % 5]
    total = int(rng.integers(max(n, m) + 2, 13))
    quantities = 1 + rng.multinomial(total - n, np.ones(n) / n)
    targets = 1 + rng.multinomial(total - m, np.ones(m) / m)
    return quantities.tolist(), rng.integers(100, 130, n).tolist(), targets.tolist()


def test_oracle_against_known_values():
    # The number of 3x3 matrices with all totals equal to r is 1, 6, 21, 55, ...
    assert [len(list(feasible_matrices([r] * 3, [r] * 3))) for r in range(4)] == [1, 6, 21, 55]
    # Two executions of one share at 1.00 and 1.02: either way each fund is 0.01 off.
    assert exact_objective([[1, 0], [0, 1]], [100, 102], [1, 1]) == Fraction(1, 100)


@pytest.mark.parametrize("case", range(25))
def test_methods_against_the_exact_optimum(case):
    quantities, cents, targets = tiny_instance(case)
    scenario = build_scenario(quantities, np.array(cents) / 100, targets)
    values = {}
    for matrix in feasible_matrices(quantities, targets):
        value = exact_objective(matrix, cents, targets)
        assert fitness(np.array(matrix), scenario) == pytest.approx(float(value), abs=1e-12)
        values[str(matrix)] = value
    optimum = min(values.values())

    assert tick_lower_bound(scenario, 0.01) <= float(optimum) + 1e-12
    result = run_ga(scenario, SMALL, seed=case)
    searched, _ = local_search(scenario, 100, seed=case)
    for allocation in (result.allocation, searched, pro_rata_allocation(scenario)):
        # The lookup itself proves feasibility: the oracle listed every feasible matrix.
        assert values[str(allocation.tolist())] >= optimum
