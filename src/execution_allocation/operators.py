"""Genetic operators that keep every individual feasible by construction.

The feasible set is the set of non-negative integer matrices with fixed row and
column sums. Adding ``+k`` and ``-k`` alternately along a closed cycle of cells
changes the matrix but none of its margins, so no repair step is needed.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .problem import Scenario

Edge = tuple[int, int, int]  # (execution, fund, sign)
FitnessFunction = Callable[[np.ndarray], float]


def random_allocation(scenario: Scenario, rng: np.random.Generator) -> np.ndarray:
    """Random feasible allocation, drawn row by row without replacement."""
    remaining = scenario.targets.copy()
    rows = []
    for quantity in scenario.quantities[:-1]:
        row = rng.multivariate_hypergeometric(remaining, int(quantity)).astype(np.int64)
        rows.append(row)
        remaining -= row
    rows.append(remaining)
    return np.vstack(rows)


def tournament(fitnesses: np.ndarray, rng: np.random.Generator, size: int) -> int:
    """Index of the best among ``size`` individuals drawn with replacement."""
    candidates = rng.integers(0, len(fitnesses), size=size)
    return int(candidates[np.argmin(fitnesses[candidates])])


def find_cycle(residual: np.ndarray, rng: np.random.Generator) -> tuple[tuple[Edge, ...], int]:
    """Random alternating cycle in ``residual = parent2 - parent1`` (must be non-zero).

    Executions and funds are the two sides of a bipartite graph. Positive cells
    are arcs execution -> fund and negative cells arcs fund -> execution. Rows and
    columns of the residual sum to zero, so every node entered can be left and the
    walk must eventually close a cycle. Returns the cycle and its capacity ``k``.
    """
    n_executions = residual.shape[0]
    positive = np.argwhere(residual > 0)
    node = int(positive[int(rng.integers(len(positive)))][0])
    first_seen = {node: 0}
    edges: list[Edge] = []
    while True:
        if node < n_executions:
            funds = np.flatnonzero(residual[node] > 0)
            fund = int(funds[int(rng.integers(funds.size))])
            edges.append((node, fund, 1))
            node = n_executions + fund
        else:
            fund = node - n_executions
            executions = np.flatnonzero(residual[:, fund] < 0)
            node = int(executions[int(rng.integers(executions.size))])
            edges.append((node, fund, -1))
        if node in first_seen:
            cycle = tuple(edges[first_seen[node] :])
            return cycle, min(abs(int(residual[i, j])) for i, j, _ in cycle)
        first_seen[node] = len(edges)


def apply_cycle(allocation: np.ndarray, cycle: tuple[Edge, ...], k: int) -> np.ndarray:
    child = allocation.copy()
    for execution, fund, sign in cycle:
        child[execution, fund] += sign * k
    return child


def guided_cycle_crossover(
    parent1: np.ndarray,
    parent2: np.ndarray,
    rng: np.random.Generator,
    evaluate: FitnessFunction,
    samples: int,
) -> np.ndarray:
    """Move ``parent1`` towards ``parent2`` along the best of up to ``samples`` cycles."""
    residual = parent2 - parent1
    if not residual.any():
        return parent1.copy()
    cycles: dict[tuple[Edge, ...], tuple[tuple[Edge, ...], int]] = {}
    for _ in range(samples * 4):  # extra draws because cycles can repeat
        cycle, k = find_cycle(residual, rng)
        cycles.setdefault(tuple(sorted(cycle)), (cycle, k))
        if len(cycles) >= samples:
            break
    children = [apply_cycle(parent1, cycle, k) for cycle, k in cycles.values()]
    return min(children, key=evaluate)


def _draw_2x2_move(
    residual: np.ndarray, rng: np.random.Generator
) -> tuple[int, int, int, int] | None:
    """Uniformly draw a 2x2 block with alternating signs, or None if there is none."""
    groups = []
    total = 0
    n_funds = residual.shape[1]
    for f1 in range(n_funds):
        for f2 in range(f1 + 1, n_funds):
            rows_a = np.flatnonzero((residual[:, f1] < 0) & (residual[:, f2] > 0))
            rows_b = np.flatnonzero((residual[:, f1] > 0) & (residual[:, f2] < 0))
            count = len(rows_a) * len(rows_b)
            if count:
                groups.append((f1, f2, rows_a, rows_b, total))
                total += count
    if total == 0:
        return None
    draw = int(rng.integers(total))
    f1, f2, rows_a, rows_b, start = next(g for g in reversed(groups) if g[4] <= draw)
    a, b = divmod(draw - start, len(rows_b))
    return int(rows_a[a]), int(rows_b[b]), f1, f2


def swap_2x2_crossover(
    parent1: np.ndarray, parent2: np.ndarray, rng: np.random.Generator, max_moves: int = 3
) -> np.ndarray:
    """Move ``parent1`` towards ``parent2`` with one to ``max_moves`` balanced 2x2 swaps."""
    child = parent1.copy()
    for _ in range(int(rng.integers(1, max_moves + 1))):
        residual = parent2 - child
        move = _draw_2x2_move(residual, rng)
        if move is None:
            break
        a, b, f1, f2 = move
        k_max = min(-residual[a, f1], residual[a, f2], residual[b, f1], -residual[b, f2])
        k = int(rng.integers(1, int(k_max) + 1))
        child[a, f1] -= k
        child[a, f2] += k
        child[b, f1] += k
        child[b, f2] -= k
    return child


def cycle_mutation(allocation: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Shift ``k`` shares around a random cycle of distinct executions and funds."""
    longest = min(7, *allocation.shape)
    if longest < 2:
        return allocation.copy()
    occupied = np.argwhere(allocation > 0)
    for _ in range(100):
        length = int(rng.integers(2, longest + 1))
        rows: list[int] = []
        funds: list[int] = []
        for index in rng.permutation(len(occupied)):
            i, j = map(int, occupied[index])
            if i not in rows and j not in funds:
                rows.append(i)
                funds.append(j)
                if len(rows) == length:
                    break
        if len(rows) < length:
            continue
        k_max = min(int(allocation[i, j]) for i, j in zip(rows, funds, strict=True))
        k = int(rng.integers(1, k_max + 1))
        child = allocation.copy()
        for position, (i, j) in enumerate(zip(rows, funds, strict=True)):
            child[i, j] -= k
            child[i, funds[(position + 1) % length]] += k
        return child
    return allocation.copy()


def guided_cycle_mutation(
    allocation: np.ndarray,
    rng: np.random.Generator,
    evaluate: FitnessFunction,
    samples: int,
    top_n: int,
) -> np.ndarray:
    """Pick one of the ``top_n`` best among up to ``samples`` distinct mutations."""
    seen = {allocation.tobytes()}
    candidates: list[tuple[float, np.ndarray]] = []
    for _ in range(samples * 3):
        child = cycle_mutation(allocation, rng)
        key = child.tobytes()
        if key not in seen:
            seen.add(key)
            candidates.append((evaluate(child), child))
        if len(candidates) >= samples:
            break
    if not candidates:
        return allocation.copy()
    candidates.sort(key=lambda item: item[0])
    return candidates[int(rng.integers(min(top_n, len(candidates))))][1]
