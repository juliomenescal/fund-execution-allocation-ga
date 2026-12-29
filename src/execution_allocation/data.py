"""CSV input/output and synthetic scenario generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .problem import Scenario, build_scenario, require_integer

FUND_COLUMNS = ["fund", "quantity"]
EXECUTION_COLUMNS = ["scenario_id", "execution_id", "quantity", "price"]

# Arbitrary illustrative order; not taken from any real portfolio.
SYNTHETIC_TARGETS = {
    "Fund A": 21_000,
    "Fund B": 14_500,
    "Fund C": 8_200,
    "Fund D": 4_300,
    "Fund E": 1_500,
    "Fund F": 500,
}
SYNTHETIC_TICK = 0.01
PRICE_PROFILES = ("uniform", "normal", "random_walk")


def _read_csv(path: str | Path, required: list[str]) -> pd.DataFrame:
    header = pd.read_csv(path, header=None, nrows=1, dtype=str).iloc[0]
    if header.duplicated().any():
        raise ValueError(f"{path}: duplicated column names")
    # Labels are read as text and never as numbers: 0007 must not become 7, nor 1.9
    # become 1. Only an empty field is missing, so a label such as NA is kept too.
    labels = {"fund": str, "scenario_id": str, "execution_id": str}
    frame = pd.read_csv(path, dtype=labels, keep_default_na=False, na_values=[""])
    if not isinstance(frame.index, pd.RangeIndex):  # pandas took extra fields as an index
        raise ValueError(f"{path}: rows have more fields than the header")
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if frame.empty or frame[required].isna().any().any():
        raise ValueError(f"{path}: file is empty or has missing values")
    return frame


def _scenario_ids(labels: pd.Series) -> pd.Series:
    """Convert scenario labels to integers, refusing any label that is not one."""
    invalid = labels[~labels.str.fullmatch(r"\d{1,18}(\.0+)?")]
    if not invalid.empty:
        raise ValueError(
            f"scenario_id must be a non-negative whole number, got {invalid.iloc[0]!r}"
        )
    ids = labels.str.split(".").str[0].astype("int64")
    if labels.nunique() != ids.nunique():
        raise ValueError("the same scenario_id is written in different ways, such as 1 and 01")
    return ids


def _fund_names(names) -> list[str]:
    """Return clean fund names, refusing blank or repeated ones."""
    clean = [str(name).strip() for name in names]
    if "" in clean:
        raise ValueError("fund names must not be blank")
    repeated = sorted({name for name in clean if clean.count(name) > 1})
    if repeated:
        raise ValueError(f"duplicated fund names: {repeated}")
    return clean


def load_scenarios(
    executions_path: str | Path,
    funds_path: str | Path,
    reference_decimals: int | None = None,
) -> tuple[list[str], list[Scenario]]:
    """Read the two input files and return fund names and scenarios ordered by id.

    Ambiguous input is rejected: every fund name, scenario id and execution id
    within a scenario must identify exactly one thing. Fund names and execution
    ids are opaque text: surrounding spaces are removed and nothing else changes,
    so 7, 007 and 7.0 are three different executions. Scenario ids are integers.
    """
    funds = _read_csv(funds_path, FUND_COLUMNS)
    executions = _read_csv(executions_path, EXECUTION_COLUMNS)
    try:
        fund_names = _fund_names(funds["fund"])
    except ValueError as error:
        raise ValueError(f"{funds_path}: {error}") from error
    try:
        executions["scenario_id"] = _scenario_ids(executions["scenario_id"])
    except ValueError as error:
        raise ValueError(f"{executions_path}: {error}") from error
    executions["execution_id"] = executions["execution_id"].str.strip()
    if (executions["execution_id"] == "").any():
        raise ValueError(f"{executions_path}: execution_id must not be blank")
    if executions.duplicated(["scenario_id", "execution_id"]).any():
        raise ValueError(f"{executions_path}: duplicated execution_id within a scenario")
    scenarios = []
    for scenario_id, group in executions.groupby("scenario_id", sort=True):
        try:
            scenario = build_scenario(
                group["quantity"].to_numpy(),
                group["price"].to_numpy(),
                funds["quantity"].to_numpy(),
                scenario_id=scenario_id,
                execution_ids=group["execution_id"].to_numpy(),
                label=str(group["profile"].iloc[0]) if "profile" in group else "",
                reference_decimals=reference_decimals,
            )
        except ValueError as error:
            raise ValueError(f"scenario {scenario_id}: {error}") from error
        scenarios.append(scenario)
    return fund_names, scenarios


def allocation_table(
    allocation: np.ndarray, scenario: Scenario, fund_names: list[str]
) -> pd.DataFrame:
    """Long-format table with one row per non-zero (execution, fund) pair."""
    fund_names = _fund_names(fund_names)
    if len(fund_names) != scenario.targets.size:
        raise ValueError(f"expected {scenario.targets.size} fund names, got {len(fund_names)}")
    rows, funds = np.nonzero(allocation)
    return pd.DataFrame(
        {
            "scenario_id": scenario.scenario_id,
            "execution_id": scenario.execution_ids[rows],
            "fund": np.asarray(fund_names)[funds],
            "quantity": allocation[rows, funds],
            "price": scenario.prices[rows],
        }
    )


def synthetic_executions(
    n_executions: int, profile: str, scenario_id: int = 1, seed: int = 0
) -> pd.DataFrame:
    """Generate one artificial order matching ``SYNTHETIC_TARGETS``.

    Sizes are a multinomial split with log-normal weights, so some executions may
    have zero shares. Prices are rounded to ``SYNTHETIC_TICK``.
    """
    n_executions = require_integer(n_executions, "n_executions", 1)
    rng = np.random.default_rng([seed, scenario_id])
    weights = rng.lognormal(sigma=1.0, size=n_executions)
    quantities = rng.multinomial(sum(SYNTHETIC_TARGETS.values()), weights / weights.sum())
    if profile == "uniform":
        prices = rng.uniform(24.0, 26.0, n_executions)
    elif profile == "normal":
        prices = rng.normal(25.0, 0.5, n_executions)
    elif profile == "random_walk":
        steps = rng.normal(0.0, 0.5 / np.sqrt(n_executions), n_executions)
        prices = 25.0 + np.cumsum(steps)
    else:
        raise ValueError(f"unknown profile {profile!r}; choose from {PRICE_PROFILES}")
    return pd.DataFrame(
        {
            "scenario_id": scenario_id,
            "execution_id": np.arange(1, n_executions + 1),
            "quantity": quantities,
            "price": np.round(prices, 2),
            "profile": profile,
        }
    )


def synthetic_scenario(
    n_executions: int, profile: str, scenario_id: int = 1, seed: int = 0
) -> Scenario:
    frame = synthetic_executions(n_executions, profile, scenario_id, seed)
    return build_scenario(
        frame["quantity"],
        frame["price"],
        list(SYNTHETIC_TARGETS.values()),
        scenario_id=scenario_id,
        label=profile,
    )
