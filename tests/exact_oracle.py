"""Exact reference solver for tiny instances, used only by the tests.

It shares no code with the package: it enumerates every feasible matrix and
evaluates the objective with rational arithmetic, so there is no rounding.
The number of matrices explodes quickly; keep to a few rows, funds and shares.
"""

from fractions import Fraction
from itertools import product


def feasible_matrices(quantities, targets):
    """Yield every non-negative integer matrix with these row and column totals."""
    if len(quantities) == 1:
        if sum(targets) == quantities[0]:
            yield [list(targets)]
        return
    for row in product(*(range(min(quantities[0], t) + 1) for t in targets)):
        if sum(row) == quantities[0]:
            left = [t - x for t, x in zip(targets, row, strict=True)]
            for rest in feasible_matrices(quantities[1:], left):
                yield [list(row), *rest]


def exact_objective(matrix, cents, targets):
    """Mean absolute deviation from the VWAP, in currency units, as a Fraction."""
    notional = sum(price * sum(row) for price, row in zip(cents, matrix, strict=True))
    vwap = Fraction(notional, sum(targets))
    deviations = [
        abs(Fraction(sum(p * row[j] for p, row in zip(cents, matrix, strict=True)), target) - vwap)
        for j, target in enumerate(targets)
    ]
    return sum(deviations) / (100 * len(targets))
