import numpy as np
import pytest

from execution_allocation import (
    average_prices,
    build_scenario,
    fitness,
    tick_lower_bound,
    validate_allocation,
)
from execution_allocation.problem import assert_feasible, population_fitness


@pytest.fixture
def scenario():
    return build_scenario([4, 6], [10.0, 20.0], [5, 5])


def test_fitness_matches_hand_calculation(scenario):
    allocation = np.array([[1, 3], [4, 2]])
    # Fund averages are 18 and 14; the VWAP is 16.
    np.testing.assert_allclose(average_prices(allocation, scenario), [18.0, 14.0])
    assert scenario.reference_price == pytest.approx(16.0)
    assert fitness(allocation, scenario) == pytest.approx(2.0)
    assert population_fitness([allocation], scenario)[0] == pytest.approx(2.0)


def test_proportional_split_has_zero_fitness(scenario):
    assert fitness(np.array([[2, 2], [3, 3]]), scenario) == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("allocation", "failed"),
    [
        ([[2, 2]], {"shape", "execution_totals", "fund_totals"}),
        ([[2.5, 1.5], [2.5, 3.5]], {"integer"}),
        ([[5, -1], [0, 6]], {"non_negative"}),
        ([[2, 3], [3, 2]], {"execution_totals"}),
        ([[1, 3], [3, 3]], {"fund_totals"}),
    ],
)
def test_each_violated_constraint_is_reported(scenario, allocation, failed):
    checks = validate_allocation(np.array(allocation), scenario)
    assert {name for name, ok in checks.items() if not ok} == failed
    with pytest.raises(RuntimeError, match="infeasible"):
        assert_feasible(np.array(allocation), scenario)


@pytest.mark.parametrize(
    ("quantities", "prices", "targets", "message"),
    [
        ([4, 6], [1.0, 2.0], [5, 6], "differs"),
        ([4, 6], [1.0, 2.0], [10, 0], "positive"),
        ([-1, 11], [1.0, 2.0], [5, 5], "non-negative"),
        ([4.5, 5.5], [1.0, 2.0], [5, 5], "whole"),
        ([4, 6], [1.0, np.nan], [5, 5], "finite"),
        ([4, 6], [1.0], [5, 5], "same length"),
        ([], [], [5, 5], "non-empty"),
    ],
)
def test_invalid_inputs_are_rejected(quantities, prices, targets, message):
    with pytest.raises(ValueError, match=message):
        build_scenario(quantities, prices, targets)


def test_zero_quantity_executions_are_dropped_but_ids_are_kept():
    scenario = build_scenario([4, 0, 6], [10.0, 99.0, 20.0], [5, 5])
    assert scenario.execution_ids.tolist() == [1, 3]
    assert scenario.reference_price == pytest.approx(16.0)


def test_rounding_the_reference_is_optional():
    args = ([1, 2], [1.0, 1.01], [1, 2])
    assert build_scenario(*args).reference_price == pytest.approx(3.02 / 3)
    assert build_scenario(*args, reference_decimals=2).reference_price == 1.01


def test_tick_lower_bound():
    # VWAP 10.005: one share cannot pay it with a 0.01 tick, two shares can.
    scenario = build_scenario([2, 2], [10.00, 10.01], [1, 1, 2])
    assert tick_lower_bound(scenario, 0.01) == pytest.approx(2 * 0.005 / 3)
    with pytest.raises(ValueError, match="multiples"):
        tick_lower_bound(scenario, 0.1)
