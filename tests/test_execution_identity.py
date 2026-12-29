"""Regression tests: an execution id must leave the program exactly as it came in.

The output is read with the standard csv module, which never converts text to
numbers, so a silent conversion inside the package cannot hide in the test.
"""

import csv

import numpy as np
import pytest

from execution_allocation import build_scenario, local_search
from execution_allocation.cli import main
from execution_allocation.data import load_scenarios

HEADER = "scenario_id,execution_id,quantity,price"

# Each group holds distinct ids. Whole columns matter: one decimal or empty-looking
# value used to turn every other id of the file into a floating-point number.
ID_GROUPS = {
    "leading zeros": ["0007", "0008"],
    "leading zeros with a decimal": ["0007", "2.5"],
    "beyond float64 integers": ["9007199254740993", "9007199254740992", "2.5"],
    "beyond int64": ["123456789012345678901234567890", "1"],
    "alphanumeric": ["EX-1a", "ex-1A", "é/7"],
    "mixed formats": ["7", "007", "7.0", "7e0", "+7", "A7"],
    "look like other types": ["True", "NA", "null", "nan", "inf", "2026-12-29"],
    "quoted": ['"a,b"', '"0010"'],
}


def write_inputs(folder, scenarios, encoding="utf-8"):
    """Write one order per id list. Quantity and price are unique to each execution."""
    rows, expected = [], {}
    for scenario_id, ids in enumerate(scenarios, start=1):
        padding = 1000 - sum(range(1, len(ids)))  # every order adds up to 1000 shares
        for k, text in enumerate(ids):
            quantity, price = (k or padding), round(10 + scenario_id + k / 100, 2)
            rows.append(f"{scenario_id},{text},{quantity},{price:.2f}")
            label = text.strip().strip('"')
            expected[str(scenario_id), label] = (quantity, price)
    (folder / "e.csv").write_text("\n".join([HEADER, *rows]) + "\n", encoding=encoding)
    (folder / "f.csv").write_text("fund,quantity\nA,600\nB,400\n", encoding=encoding)
    return expected


def solve(folder):
    main(
        ["solve", "--executions", str(folder / "e.csv"), "--funds", str(folder / "f.csv")]
        + ["--out", str(folder / "out"), "--population", "4", "--generations", "2"]
    )
    with open(folder / "out" / "allocations.csv", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def check_output(rows, expected):
    quantities, prices, seen = {}, {}, set()
    for row in rows:
        key = row["scenario_id"], row["execution_id"]
        assert (*key, row["fund"]) not in seen
        seen.add((*key, row["fund"]))
        quantities[key] = quantities.get(key, 0) + int(row["quantity"])
        prices.setdefault(key, set()).add(float(row["price"]))
    assert quantities == {key: quantity for key, (quantity, _) in expected.items()}
    assert prices == {key: {price} for key, (_, price) in expected.items()}


@pytest.mark.parametrize("ids", ID_GROUPS.values(), ids=ID_GROUPS.keys())
def test_loader_keeps_every_id_as_text(tmp_path, ids):
    expected = write_inputs(tmp_path, [ids])
    _, [scenario] = load_scenarios(tmp_path / "e.csv", tmp_path / "f.csv")
    loaded = zip(scenario.execution_ids, scenario.quantities, scenario.prices, strict=True)
    assert {("1", i): (q, pytest.approx(p)) for i, q, p in loaded} == expected


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"], ids=["plain", "with BOM"])
def test_command_line_keeps_ids_quantities_and_prices_together(tmp_path, encoding):
    expected = write_inputs(tmp_path, list(ID_GROUPS.values()), encoding)
    check_output(solve(tmp_path), expected)


@pytest.mark.parametrize("ids", ID_GROUPS.values(), ids=ID_GROUPS.keys())
def test_command_line_keeps_ids_of_a_single_order(tmp_path, ids):
    expected = write_inputs(tmp_path, [ids])
    check_output(solve(tmp_path), expected)


def test_only_surrounding_spaces_are_removed(tmp_path):
    expected = write_inputs(tmp_path, [[" 0007 ", "a  b"]])
    assert set(expected) == {("1", "0007"), ("1", "a  b")}
    check_output(solve(tmp_path), expected)


def test_the_same_id_can_appear_in_different_scenarios(tmp_path):
    expected = write_inputs(tmp_path, [["007", "8"], ["007", "9"]])
    check_output(solve(tmp_path), expected)


@pytest.mark.parametrize(
    ("ids", "message"),
    [
        (["", "8"], "missing values"),
        (["   ", "8"], "execution_id must not be blank"),
        (["007", "007"], "duplicated execution_id"),
        (["007", " 007 "], "duplicated execution_id"),
        (['"007"', "007"], "duplicated execution_id"),
    ],
)
def test_empty_or_repeated_ids_are_refused(tmp_path, capsys, ids, message):
    write_inputs(tmp_path, [ids])
    with pytest.raises(SystemExit):
        solve(tmp_path)
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("label", ["NA", "null", "007"])
def test_fund_names_that_look_like_other_types_are_kept(tmp_path, label):
    write_inputs(tmp_path, [["1", "2"]])
    (tmp_path / "f.csv").write_text(f"fund,quantity\n{label},600\nB,400\n")
    assert {row["fund"] for row in solve(tmp_path)} == {label, "B"}


@pytest.mark.parametrize(
    "start",
    [
        [["2", "2"], ["3", "3"]],
        "abc",
        [[None, 2], [3, 3]],
        [[2, 2], [3]],
        {"a": 1},
        np.array([[2, 2], [3, 3]], dtype=complex),
        np.array([[2, 2], [3, 3]], dtype="datetime64[s]"),
    ],
    ids=["text", "string", "None", "ragged", "dict", "complex", "dates"],
)
def test_local_search_raises_value_error_for_any_unusable_start(start):
    scenario = build_scenario([4, 6], [1.0, 2.0], [5, 5])
    with pytest.raises(ValueError):
        local_search(scenario, 5, start=start)


@pytest.mark.parametrize("dtype", [object, np.int32, float])
def test_local_search_still_accepts_whole_numbers_of_any_type(dtype):
    scenario = build_scenario([4, 6], [1.0, 2.0], [5, 5])
    start = np.array([[4, 0], [1, 5]], dtype=dtype)
    allocation, _ = local_search(scenario, 1, start=start)
    assert allocation.tolist() == [[4, 0], [1, 5]]
    assert allocation.dtype == np.int64
