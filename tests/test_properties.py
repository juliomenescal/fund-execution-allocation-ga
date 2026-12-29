"""Feasibility of every operator over many shapes, checked without package helpers."""

import numpy as np
import pytest

from execution_allocation import build_scenario, fitness, local_search, pro_rata_allocation
from execution_allocation.operators import (
    cycle_mutation,
    guided_cycle_crossover,
    guided_cycle_mutation,
    random_allocation,
    swap_2x2_crossover,
)

# (executions, funds, shares): degenerate, sparse (few shares per cell) and dense.
SHAPES = [
    (1, 1, 1),
    (1, 6, 40),
    (9, 1, 40),
    (2, 2, 2),
    (2, 2, 1000),
    (12, 8, 12),
    (40, 7, 60),
    (5, 9, 5000),
    (60, 3, 900_000),
]


def check(allocation, quantities, targets):
    assert allocation.dtype == np.int64
    assert allocation.shape == (len(quantities), len(targets))
    assert allocation.min() >= 0
    assert allocation.sum(axis=1).tolist() == quantities
    assert allocation.sum(axis=0).tolist() == targets


def make_case(shape, seed):
    n, m, total = shape
    rng = np.random.default_rng([seed, n, m])
    quantities = rng.multinomial(total, rng.dirichlet(np.ones(n)))  # may contain zeros
    targets = 1 + rng.multinomial(total - m, np.ones(m) / m)
    prices = rng.integers(100, 5000, n) / 100
    scenario = build_scenario(quantities, prices, targets)
    return scenario, quantities[quantities > 0].tolist(), targets.tolist(), rng


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_long_operator_chains_stay_feasible(shape, seed):
    scenario, quantities, targets, rng = make_case(shape, seed)

    def evaluate(x):
        check(x, quantities, targets)  # every candidate, not only the chosen one
        return fitness(x, scenario)

    a, b = random_allocation(scenario, rng), random_allocation(scenario, rng)
    for _ in range(25):
        before = a.copy(), b.copy()
        children = [
            guided_cycle_crossover(a, b, rng, evaluate, 4),
            swap_2x2_crossover(a, b, rng),
            cycle_mutation(a, rng),
            guided_cycle_mutation(b, rng, evaluate, 4, 2),
        ]
        for child in children:
            check(child, quantities, targets)
        assert np.array_equal(a, before[0]) and np.array_equal(b, before[1])
        a, b = (children[i] for i in rng.choice(4, size=2, replace=False))


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_baselines_are_feasible_for_every_shape(shape, seed):
    scenario, quantities, targets, _ = make_case(shape, seed)
    pro_rata = pro_rata_allocation(scenario)
    check(pro_rata, quantities, targets)
    for start in (None, pro_rata):
        allocation, value = local_search(scenario, 60, seed, start)
        check(allocation, quantities, targets)
        assert value == fitness(allocation, scenario)


def test_repeated_crossover_reaches_the_second_parent():
    """Each guided cycle removes part of the difference, so the walk must terminate there."""
    scenario, _, _, rng = make_case((12, 5, 300), 0)
    child, target = random_allocation(scenario, rng), random_allocation(scenario, rng)
    for _ in range(int(np.abs(target - child).sum())):
        child = guided_cycle_crossover(child, target, rng, lambda x: 0.0, 2)
    assert np.array_equal(child, target)
