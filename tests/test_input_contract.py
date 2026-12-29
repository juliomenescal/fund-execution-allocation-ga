"""Regression tests: ambiguous or invalid input must be refused, never guessed."""

import numpy as np
import pytest

from execution_allocation import (
    GAConfig,
    build_scenario,
    fitness,
    local_search,
    run_ga,
    validate_allocation,
)
from execution_allocation.cli import main
from execution_allocation.data import allocation_table, load_scenarios
from execution_allocation.problem import MAX_ORDER_SHARES

FUNDS = "fund,quantity\nA,3\nB,2\n"
HEADER = "scenario_id,execution_id,quantity,price\n"
VALID = HEADER + "1,1,5,10.0\n"


def load(tmp_path, executions=VALID, funds=FUNDS):
    (tmp_path / "executions.csv").write_text(executions)
    (tmp_path / "funds.csv").write_text(funds)
    return load_scenarios(tmp_path / "executions.csv", tmp_path / "funds.csv")


@pytest.mark.parametrize(
    ("funds", "message"),
    [
        ("A,3\nA,2\n", "duplicated fund names"),
        ("A,3\nA ,2\n", "duplicated fund names"),
        ("  ,3\nB,2\n", "blank"),
        (",3\nB,2\n", "missing values"),
        ("A,three\nB,2\n", "numbers only"),
    ],
)
def test_bad_funds_are_rejected(tmp_path, funds, message):
    with pytest.raises(ValueError, match=message):
        load(tmp_path, funds="fund,quantity\n" + funds)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ("1.1,1,5,10\n1.9,1,5,10\n", "scenario_id must be"),
        ("-1,1,5,10\n", "scenario_id must be"),
        ("x,1,5,10\n", "scenario_id must be"),
        ("1,1,2,10\n01,2,3,10\n", "different ways"),
        ("1,1,2,10\n1,1,3,10\n", "duplicated execution_id"),
        ("1,a,2,10\n1,a ,3,10\n", "duplicated execution_id"),
        ("1,a,2,10\n1, ,3,10\n", "blank"),
        ("1,1,5,0\n", "positive"),
        ("1,1,5,-2\n", "positive"),
        ("1,1,five,10\n", "numbers only"),
        ("1,1,5,1e308\n", "too large"),
        ("99,1,1,5,10\n", "more fields"),
    ],
)
def test_bad_executions_are_rejected(tmp_path, rows, message):
    with pytest.raises(ValueError, match=message):
        load(tmp_path, HEADER + rows)


def test_duplicated_columns_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="duplicated column names"):
        load(tmp_path, "scenario_id,execution_id,quantity,price,quantity\n1,1,5,10,7\n")


def test_valid_labels_are_preserved(tmp_path):
    names, scenarios = load(
        tmp_path,
        HEADER + "10,b7,5,10\n2.0,x,2,10\n2.0,y,3,11\n",
        "fund,quantity\n001, 3\n Growth fund ,2\n",
    )
    assert names == ["001", "Growth fund"]
    assert [s.scenario_id for s in scenarios] == [2, 10]
    assert [s.execution_ids.tolist() for s in scenarios] == [["x", "y"], ["b7"]]


def test_text_quantity_is_a_clean_command_line_error(tmp_path, capsys):
    (tmp_path / "e.csv").write_text(HEADER + "1,1,five,10\n")
    (tmp_path / "f.csv").write_text(FUNDS)
    with pytest.raises(SystemExit):
        main(
            ["solve", "--executions", str(tmp_path / "e.csv"), "--funds", str(tmp_path / "f.csv")]
            + ["--out", str(tmp_path / "out")]
        )
    assert "scenario 1: quantities must contain numbers only" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(("names", "message"), [(["A", "A"], "duplicated"), (["A"], "expected 2")])
def test_allocation_table_needs_one_distinct_name_per_fund(names, message):
    scenario = build_scenario([4, 6], [1.0, 2.0], [5, 5])
    with pytest.raises(ValueError, match=message):
        allocation_table(np.array([[2, 2], [3, 3]]), scenario, names)


@pytest.mark.parametrize("scenario_id", [1.5, "1", -1])
def test_scenario_id_is_never_coerced(scenario_id):
    with pytest.raises(ValueError, match="scenario_id"):
        build_scenario([4, 6], [1.0, 2.0], [5, 5], scenario_id=scenario_id)


def test_repeated_execution_ids_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        build_scenario([4, 6], [1.0, 2.0], [5, 5], execution_ids=[1, 1])


def test_order_size_limit():
    half = (MAX_ORDER_SHARES - 1) // 2
    scenario = build_scenario([half, half + 1], [1.0, 2.0], [half + 1, half])
    assert run_ga(scenario, GAConfig(population_size=2, generations=1)).evaluations > 0
    with pytest.raises(ValueError, match="at most"):
        build_scenario([MAX_ORDER_SHARES, 1], [1.0, 2.0], [MAX_ORDER_SHARES, 1])


def test_scenario_arrays_are_independent_and_read_only():
    targets = np.array([5, 5])
    scenario = build_scenario([4, 6], [1.0, 2.0], targets)
    targets[0] = 99
    assert scenario.targets.tolist() == [5, 5]
    with pytest.raises(ValueError, match="read-only"):
        scenario.targets[0] = 99


def test_totals_that_match_only_through_overflow_are_invalid():
    scenario = build_scenario([4, 6], [1.0, 2.0], [5, 5])
    allocation = np.array([[2**63 - 1, 2**63 - 1, 6], [1, 1, 4]])
    wide = build_scenario([4, 6], [1.0, 2.0], [1, 1, 8])
    assert allocation.sum(axis=1)[0] == 4  # wraps around int64
    assert not validate_allocation(allocation, wide)["execution_totals"]
    assert all(validate_allocation(np.array([[2, 2], [3, 3]]), scenario).values())


@pytest.mark.parametrize("budget", [1, 50])
@pytest.mark.parametrize(
    "start",
    [
        [[0, 0], [0, 0]],
        [[5, -1], [0, 6]],
        [[2.5, 1.5], [2.5, 3.5]],
        [[4, 6]],
        [[2, 2, 0], [3, 3, 0]],
        [[np.nan, 4], [5, 1]],
    ],
)
def test_local_search_rejects_an_infeasible_start(start, budget):
    scenario = build_scenario([4, 6], [1.0, 2.0], [5, 5])
    with pytest.raises(ValueError, match="start is not a feasible allocation"):
        local_search(scenario, budget, start=np.array(start))


@pytest.mark.parametrize(
    "arguments",
    [{"evaluations": v} for v in (0, -5, 2.5, "10", None)]
    + [{"evaluations": 5, "seed": v} for v in (1.9, -1)],
)
def test_local_search_rejects_an_invalid_configuration(arguments):
    scenario = build_scenario([4, 6], [1.0, 2.0], [5, 5])
    with pytest.raises(ValueError, match="must be"):
        local_search(scenario, **arguments)


def test_local_search_budget_of_one_returns_the_start_unchanged():
    scenario = build_scenario([4, 6], [1.0, 2.0], [5, 5])
    start = np.array([[4, 0], [1, 5]])
    allocation, value = local_search(scenario, 1, start=start)
    assert np.array_equal(allocation, start) and allocation is not start
    assert value == fitness(start, scenario)


@pytest.mark.parametrize("name", ["population_size", "generations", "tournament_size"])
def test_ga_rejects_fractional_settings(name):
    with pytest.raises(ValueError, match=name):
        GAConfig(**{name: 2.5})
    with pytest.raises(ValueError, match="seed"):
        run_ga(build_scenario([4, 6], [1.0, 2.0], [5, 5]), seed=1.9)
