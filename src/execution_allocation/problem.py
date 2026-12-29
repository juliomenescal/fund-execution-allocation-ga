"""Problem definition: scenarios, constraints, objective and a lower bound.

An allocation is an integer matrix ``X`` of shape (executions, funds), where
``X[i, j]`` is the number of shares of execution ``i`` assigned to fund ``j``.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass

import numpy as np

# NumPy's hypergeometric sampler needs fewer than 1e9 shares per order. The limit
# also keeps every integer sum far from int64 overflow and exact as a float.
MAX_ORDER_SHARES = 10**9 - 1


@dataclass(frozen=True)
class Scenario:
    """One fully executed order. Only executions with quantity > 0 are kept.

    Create it with :func:`build_scenario`, which validates the inputs and makes
    the arrays read-only. Calling the class directly skips those checks.
    """

    scenario_id: int
    execution_ids: np.ndarray
    quantities: np.ndarray
    prices: np.ndarray
    targets: np.ndarray
    reference_price: float
    label: str = ""


def require_integer(value, name: str, minimum: int) -> int:
    """Return ``value`` as an int, refusing to truncate fractions or parse text."""
    try:
        integer = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be a whole number, got {value!r}") from None
    if integer < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {integer}")
    return integer


def _as_integers(values, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D sequence")
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain numbers only")
    if not np.all(np.isfinite(array)) or np.any(array != np.floor(array)):
        raise ValueError(f"{name} must contain finite whole numbers")
    if np.any(array < 0):
        raise ValueError(f"{name} must be non-negative")
    if array.sum(dtype=float) > MAX_ORDER_SHARES:
        raise ValueError(f"{name} must add up to at most {MAX_ORDER_SHARES} shares")
    return array.astype(np.int64)


def build_scenario(
    quantities,
    prices,
    targets,
    *,
    scenario_id: int = 0,
    execution_ids=None,
    label: str = "",
    reference_decimals: int | None = None,
) -> Scenario:
    """Validate raw inputs and build a :class:`Scenario`.

    The reference price is the order's volume-weighted average price (VWAP).
    ``reference_decimals`` optionally rounds it. Rounding makes a zero objective
    unreachable, because the fund averages always recombine to the exact VWAP.
    """
    scenario_id = require_integer(scenario_id, "scenario_id", 0)
    quantities = _as_integers(quantities, "quantities")
    targets = _as_integers(targets, "targets")
    prices = np.asarray(prices, dtype=float)
    if execution_ids is None:
        execution_ids = np.arange(1, quantities.size + 1)
    execution_ids = np.asarray(execution_ids)

    if prices.shape != quantities.shape or execution_ids.shape != quantities.shape:
        raise ValueError("quantities, prices and execution_ids must have the same length")
    if not np.all(np.isfinite(prices)) or np.any(prices <= 0):
        raise ValueError("prices must be finite and positive")
    if len(set(execution_ids.tolist())) != execution_ids.size:
        raise ValueError("execution_ids must be unique")
    if np.any(targets <= 0):
        raise ValueError("fund targets must be positive")
    if quantities.sum() != targets.sum():
        raise ValueError(
            f"executed quantity ({quantities.sum()}) differs from the sum of "
            f"fund targets ({targets.sum()})"
        )

    keep = quantities > 0
    quantities, prices, execution_ids = quantities[keep], prices[keep], execution_ids[keep]
    with np.errstate(over="ignore"):
        reference = float(np.dot(quantities, prices) / quantities.sum())
    if not np.isfinite(reference):
        raise ValueError("prices are too large to compute the order's average price")
    if reference_decimals is not None:
        reference = round(reference, reference_decimals)
    for array in (execution_ids, quantities, prices, targets):
        array.setflags(write=False)
    return Scenario(
        scenario_id=scenario_id,
        execution_ids=execution_ids,
        quantities=quantities,
        prices=prices,
        targets=targets,
        reference_price=reference,
        label=label,
    )


def validate_allocation(allocation: np.ndarray, scenario: Scenario) -> dict[str, bool]:
    """Return one flag per constraint; the allocation is feasible if all are true."""
    allocation = np.asarray(allocation)
    shape_ok = allocation.shape == (scenario.quantities.size, scenario.targets.size)
    return {
        "shape": shape_ok,
        "integer": bool(np.all(allocation == np.floor(allocation))),
        "non_negative": bool(np.all(allocation >= 0)),
        # The upper bound on each cell also rules out sums that match only by overflow.
        "execution_totals": shape_ok
        and bool(np.all(allocation <= scenario.quantities.sum()))
        and np.array_equal(allocation.sum(axis=1), scenario.quantities),
        "fund_totals": shape_ok and np.array_equal(allocation.sum(axis=0), scenario.targets),
    }


def assert_feasible(allocation: np.ndarray, scenario: Scenario) -> None:
    checks = validate_allocation(allocation, scenario)
    if not all(checks.values()):
        failed = [name for name, ok in checks.items() if not ok]
        raise RuntimeError(f"infeasible allocation, failed checks: {failed}")


def average_prices(allocation: np.ndarray, scenario: Scenario) -> np.ndarray:
    """Average price paid by each fund."""
    return (allocation * scenario.prices[:, None]).sum(axis=0) / scenario.targets


def fitness(allocation: np.ndarray, scenario: Scenario) -> float:
    """Mean absolute deviation of fund average prices from the reference (minimised)."""
    return float(np.mean(np.abs(average_prices(allocation, scenario) - scenario.reference_price)))


def population_fitness(population: list[np.ndarray], scenario: Scenario) -> np.ndarray:
    """Vectorised :func:`fitness` for a whole population."""
    notionals = np.einsum("pef,e->pf", np.stack(population), scenario.prices, optimize=True)
    return np.mean(np.abs(notionals / scenario.targets - scenario.reference_price), axis=1)


def tick_lower_bound(scenario: Scenario, tick: float) -> float:
    """Lower bound on the fitness when every price is a multiple of ``tick``.

    A fund's notional is then an integer number of ticks, so it can only get as
    close to ``reference * target`` as the nearest integer. The bound treats funds
    independently and is therefore valid but not necessarily attainable.
    """
    if tick <= 0:
        raise ValueError("tick must be positive")
    in_ticks = scenario.prices / tick
    if not np.allclose(in_ticks, np.rint(in_ticks), rtol=0.0, atol=1e-6):
        raise ValueError("prices are not multiples of tick")
    ideal = scenario.reference_price * scenario.targets / tick
    return float(np.mean(np.abs(ideal - np.rint(ideal)) * tick / scenario.targets))
