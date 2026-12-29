import numpy as np
import pytest

from execution_allocation import build_scenario, fitness
from execution_allocation.data import synthetic_scenario
from execution_allocation.operators import (
    _draw_2x2_move,
    apply_cycle,
    cycle_mutation,
    find_cycle,
    guided_cycle_crossover,
    guided_cycle_mutation,
    random_allocation,
    swap_2x2_crossover,
    tournament,
)
from execution_allocation.problem import assert_feasible


@pytest.fixture(scope="module")
def scenario():
    return synthetic_scenario(30, "normal")


def test_operators_always_return_feasible_children(scenario):
    rng = np.random.default_rng(0)

    def evaluate(x):
        return fitness(x, scenario)

    for _ in range(200):
        parent1 = random_allocation(scenario, rng)
        parent2 = random_allocation(scenario, rng)
        before = parent1.copy(), parent2.copy()
        for child in (
            parent1,
            guided_cycle_crossover(parent1, parent2, rng, evaluate, 4),
            swap_2x2_crossover(parent1, parent2, rng),
            cycle_mutation(parent1, rng),
            guided_cycle_mutation(parent1, rng, evaluate, 4, 2),
        ):
            assert_feasible(child, scenario)
        assert np.array_equal(parent1, before[0])
        assert np.array_equal(parent2, before[1])


def test_crossovers_move_towards_the_second_parent(scenario):
    rng = np.random.default_rng(1)
    for _ in range(50):
        parent1 = random_allocation(scenario, rng)
        parent2 = random_allocation(scenario, rng)
        distance = np.abs(parent2 - parent1).sum()
        guided = guided_cycle_crossover(parent1, parent2, rng, lambda x: 0.0, 4)
        assert np.abs(parent2 - guided).sum() < distance
        assert np.abs(parent2 - swap_2x2_crossover(parent1, parent2, rng)).sum() < distance


def test_cycle_uses_alternating_signs_within_capacity(scenario):
    rng = np.random.default_rng(2)
    parent1 = random_allocation(scenario, rng)
    parent2 = random_allocation(scenario, rng)
    residual = parent2 - parent1
    for _ in range(50):
        cycle, k = find_cycle(residual, rng)
        assert sum(sign for _, _, sign in cycle) == 0
        assert all(residual[i, j] * sign >= k > 0 for i, j, sign in cycle)
        assert_feasible(apply_cycle(parent1, cycle, k), scenario)


@pytest.mark.parametrize("gap", [1, 2, 3, 4])
def test_2x2_move_is_found_for_even_and_odd_gaps(gap):
    """Regression: the original predicate, ``(a < 0) & b > 0``, tested b's lowest bit."""
    residual = np.array([[-gap, gap], [gap, -gap]])
    assert _draw_2x2_move(residual, np.random.default_rng(0)) == (0, 1, 0, 1)


def test_2x2_move_never_selects_two_deficits():
    residual = np.array([[-1, -1, 2], [1, 1, -2]])
    rng = np.random.default_rng(0)
    for _ in range(50):
        a, b, f1, f2 = _draw_2x2_move(residual, rng)
        assert residual[a, f1] < 0 < residual[a, f2]
        assert residual[b, f2] < 0 < residual[b, f1]


def test_identical_parents_are_returned_unchanged(scenario):
    rng = np.random.default_rng(3)
    parent = random_allocation(scenario, rng)
    assert np.array_equal(guided_cycle_crossover(parent, parent, rng, lambda x: 0.0, 4), parent)
    assert np.array_equal(swap_2x2_crossover(parent, parent, rng), parent)


def test_guided_operators_select_by_fitness(scenario):
    rng = np.random.default_rng(4)
    parent1 = random_allocation(scenario, rng)
    parent2 = random_allocation(scenario, rng)
    seen = []

    def evaluate(x):
        seen.append(fitness(x, scenario))
        return seen[-1]

    child = guided_cycle_crossover(parent1, parent2, rng, evaluate, 8)
    assert fitness(child, scenario) == min(seen)
    seen.clear()
    child = guided_cycle_mutation(parent1, rng, evaluate, 8, 2)
    assert fitness(child, scenario) in sorted(seen)[:2]


def test_mutation_always_moves_shares_when_it_can(scenario):
    rng = np.random.default_rng(6)
    allocation = random_allocation(scenario, rng)
    for _ in range(200):
        assert not np.array_equal(cycle_mutation(allocation, rng), allocation)


def test_mutation_without_freedom_returns_a_copy():
    for scenario in (build_scenario([5], [10.0], [2, 3]), build_scenario([2, 3], [1.0, 2.0], [5])):
        rng = np.random.default_rng(0)
        allocation = random_allocation(scenario, rng)
        assert_feasible(allocation, scenario)
        assert np.array_equal(cycle_mutation(allocation, rng), allocation)


def test_tournament_prefers_lower_fitness():
    rng = np.random.default_rng(5)
    values = np.array([0.0, 1.0, 2.0, 3.0])
    wins = np.bincount([tournament(values, rng, 3) for _ in range(500)], minlength=4)
    assert wins[0] > wins[1] > wins[3]
