"""Integer allocation of trade executions across funds with constraint-preserving moves."""

from .baselines import local_search, pro_rata_allocation
from .ga import GAConfig, GAResult, run_ga
from .problem import (
    Scenario,
    average_prices,
    build_scenario,
    fitness,
    tick_lower_bound,
    validate_allocation,
)

__all__ = [
    "GAConfig",
    "GAResult",
    "Scenario",
    "average_prices",
    "build_scenario",
    "fitness",
    "local_search",
    "pro_rata_allocation",
    "run_ga",
    "tick_lower_bound",
    "validate_allocation",
]
