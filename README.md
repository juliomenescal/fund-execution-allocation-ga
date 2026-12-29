![Constraint-Preserving Fund Execution Allocation: integer optimization for financial trade allocation](docs/banner.svg)

# Constraint-Preserving Fund Execution Allocation

**Constraint-preserving combinatorial optimization for financial trade allocation, in Python and NumPy.**

A portfolio manager buys one stock for several funds with a single order. The order is filled in many executions at different prices. Every share must then go to a fund, in whole units, so that each fund gets exactly its target quantity and pays an average price as close as possible to the order's.

I designed the integer model and a genetic algorithm (GA) whose moves **never break the allocation constraints**, then tested the GA against simpler methods and reported where it loses.

I originally developed the algorithm during a technical challenge in the selection process of **Bahia Asset**, a Brazilian asset manager. This repository is my own later, independent version and uses synthetic data only. The firm has not adopted, sponsored or endorsed it, and nothing here implies that I worked there. The later work was done with AI assistance: see [Origin and contributions](#origin-and-contributions).

![A cycle move takes 20 shares from three cells and gives them to three others; every row and column total stays the same](docs/cycle_move.svg)

## Results at a glance

On twelve synthetic orders, with five random seeds each:

- **Feasible by construction.** Every operator keeps whole shares, exact execution totals and exact fund totals, with no repair step.
- **Close to a theoretical limit.** The GA finishes at a median of 1.15 times a lower bound that no allocation can beat. Rounding a pro-rata split finishes at about 620 times that bound.
- **The GA is not the best method here.** From 100 executions upwards, a plain local search using the same moves and the same number of evaluations usually matches or beats it, and it is about 1.5 to 3 times faster.

The useful idea is the move design more than the population. These numbers measure optimisation quality, not money saved.

![Distance to the lower bound for the GA and local search, by order size](results/comparison.png)

*Each dot is one run, divided by the lower bound of its own order. A value of exactly 1 is a proven optimum. Runs with 20 executions vary most, for every method.*

**Topics:** combinatorial optimization, constraint-preserving algorithms, genetic algorithms, mathematical modeling, quantitative finance, experimental evaluation, Python software engineering, reproducible research.

## The problem

![Three executions at different prices divided among three funds, with fixed totals on both sides](docs/allocation_problem.svg)

An allocation is an integer matrix $X$ with one row per execution and one column per fund. Execution $i$ has quantity $q_i$ and price $P_i$; fund $j$ has target quantity $Q_j$; and $\sum_i q_i = \sum_j Q_j$. The number of shares of execution $i$ given to fund $j$ is $X_{ij}$:

```math
\min_X \; \frac{1}{m}\sum_{j=1}^{m}\left|\frac{\sum_i X_{ij}P_i}{Q_j} - P^{*}\right|
\quad\text{s.t.}\quad
\sum_j X_{ij}=q_i,\quad \sum_i X_{ij}=Q_j,\quad X_{ij}\in\mathbb{Z}_{\ge 0}
```

$P^{*}$ is the order's volume-weighted average price (VWAP). The objective is the mean absolute deviation of the funds' average prices, in currency per share. Every fund has the same weight, whatever its size.

- **Total cost is fixed.** The executions have already happened, so an allocation only changes who receives which price.
- **Whole shares make it hard.** If shares were divisible, the proportional split $X_{ij}=q_iQ_j/\sum_k Q_k$ would give a deviation of zero.
- **Lower bound.** If all prices are multiples of a tick $\tau$, each fund's cost is a whole number of ticks, so it can only get as close to $P^{*}Q_j$ as the nearest tick. Averaging these unavoidable gaps gives a bound that no allocation can beat. It treats funds independently, so it may not be attainable.

## Why the moves are always feasible

Standard crossover and mutation would break the row and column totals. Here every operator adds and subtracts the same amount $k$ alternately around a closed **cycle** of cells, as in the diagram above.

**A cycle move preserves feasibility.** Each row and column on the cycle has one cell that gains $k$ and one that loses $k$, so its total does not change. With integer $k$ no larger than the smallest cell that loses shares, all entries remain non-negative integers.

**Two different parents always share a cycle.** Let $D$ be the second parent minus the first. Its rows and columns all sum to zero. Read positive cells as arcs from execution to fund, and negative cells as arcs from fund to execution. Any node that can be entered can then be left, and there are finitely many nodes, so a walk must close a cycle. Limiting $k$ to the smallest $|D_{ij}|$ on the cycle moves the child strictly closer to the second parent.

These arguments are about **feasibility**. They say nothing about **optimality**: the GA and local search are heuristics and can stop at an allocation that is valid but not the best.

![The genetic algorithm: rank, select, cross over and mutate for 200 generations, with cycle moves in the last two steps](docs/genetic_algorithm.svg)

| Component | Choice |
|---|---|
| Initial population | Multivariate hypergeometric draws, row by row |
| Selection | Tournament of 3 |
| Crossover (90%) | Guided cycle: up to 8 cycles towards the second parent, keep the best child |
| Crossover (10%) | One to three random 2×2 swaps towards the second parent |
| Mutation | Up to 8 random cycles over 2 to 7 funds; choose one of the best 2 |
| Mutation rate | 0.15, 0.25 or 0.45 as diversity falls; at least 0.55 after 12 stagnant generations |
| Elitism, stopping | 1 individual; fixed 200 generations with a population of 50 |

The limit of 7 is an inherited setting, not a mathematical requirement. One evaluation costs $O(nm)$ for $n$ executions and $m$ funds, and a run uses roughly 60,000 to 75,000 of them.

## Quick start

Requires Python 3.10 or later. The library depends only on NumPy and pandas.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

```bash
execution-allocation solve --executions examples/executions.csv --funds examples/funds.csv --out output --workers 3
```

This writes `allocations.csv`, with one row for each execution and fund that share at least one unit, and `summary.csv`. From Python:

```python
from execution_allocation import build_scenario, run_ga

scenario = build_scenario(
    quantities=[400, 350, 250], prices=[10.02, 9.98, 10.05], targets=[600, 300, 100]
)
result = run_ga(scenario, seed=42)
print(result.fitness)
print(result.allocation)
```

**Input rules.** The files need the columns `fund, quantity` and `scenario_id, execution_id, quantity, price`. Anything ambiguous is refused with an error instead of being guessed:

- Fund names must be unique, and execution ids must be unique within a scenario. Both are kept as text, exactly as written except for surrounding spaces: `7`, `007` and `7.0` are three different executions.
- Scenario ids are whole numbers, so `007` is written back as `7`. Using both forms in one file is an error.
- Quantities must be whole and non-negative, targets and prices positive, and the executed total must equal the sum of the targets.
- An order can have at most 999,999,999 shares, a limit of NumPy's hypergeometric sampler.

`execution-allocation generate --help` creates more synthetic inputs.

## Experiments

[`run_experiments.py`](experiments/run_experiments.py) builds synthetic orders of 50,000 shares split across six invented funds, with 20, 100, 300 or 1,000 executions and uniform, normal or random-walk prices around 25.00 on a 0.01 tick. That gives twelve orders, each solved with five seeds. The 15 runs per size therefore cover **three different orders**, not fifteen. Local search receives exactly as many evaluations as the paired GA run.

Median final fitness, in currency per share (lower is better):

| Method | 20 executions | 100 executions | 300 executions | 1,000 executions |
|---|---:|---:|---:|---:|
| Pro-rata rounding | 1.45e-4 | 7.13e-4 | 1.23e-3 | 2.87e-3 |
| Local search, random start | 1.95e-6 | 1.70e-6 | 6.41e-7 | **1.66e-6** |
| Local search, pro-rata start | 1.81e-6 | 1.73e-6 | **5.91e-7** | **1.66e-6** |
| Genetic algorithm | **9.71e-7** | 2.16e-6 | 7.26e-7 | 1.85e-6 |
| *Lower bound* | *8.07e-7* | *1.49e-6* | *5.91e-7* | *1.58e-6* |

GA wins / ties / losses over 15 paired runs. Differences up to 1e-12 count as ties, because they are floating-point noise:

| Opponent | 20 executions | 100 executions | 300 executions | 1,000 executions |
|---|---:|---:|---:|---:|
| Local search, random start | 13 / 0 / 2 | 6 / 2 / 7 | 6 / 0 / 9 | 0 / 8 / 7 |
| Local search, pro-rata start | 13 / 1 / 1 | 1 / 4 / 10 | 2 / 3 / 10 | 0 / 8 / 7 |

- **Where the GA wins.** It won most runs with 20 executions. With 1,000 it never won.
- **By order instead of by run.** Comparing medians over the five seeds, the GA beat local search from the pro-rata start in 3 of the 12 orders, and from a random start in 4.
- **Time.** Median GA time ranged from 33 to 52 seconds per run on a laptop, about 1.5 to 3 times the local search time ([chart](results/runtime.png)). Local search was faster in 118 of the 120 pairs. Several processes ran at once, so times are approximate. Extra evaluations can never make local search worse, so comparing at equal time would generally favour it further.
- **Reaching the bound.** Local search reached the lower bound, which proves optimality, in 6 of its 120 runs. The GA did not in any of 60. The six cases were also confirmed in exact rational arithmetic.

![GA convergence and population diversity](results/convergence.png)

Most of the improvement comes in the first 25 to 50 generations, and diversity collapses within about 10 generations on the larger orders. After that the GA behaves much like a local search around one solution. This is consistent with the comparison above but does not prove the cause.

**Design variants**, on the three orders with 100 executions:

| Variant | Median fitness | Worst fitness | Median evaluations |
|---|---:|---:|---:|
| Default (90% guided cycles, 10% 2×2) | 2.16e-6 | 2.88e-6 | 65,005 |
| Guided crossover only | 2.28e-6 | 3.08e-6 | 65,606 |
| 2×2 crossover only | 1.66e-6 | 3.12e-6 | 48,090 |
| Population 25, 400 generations | 2.16e-6 | 3.33e-6 | 60,198 |
| Unguided mutation | 2.95e-6 | 6.34e-6 | 32,380 |

Unguided mutation is the weakest, but it also used about half the evaluations. The other differences are too small for 15 runs to support choosing one setting over another.

## Reproducing the benchmark

```bash
python -m venv .venv-experiments
source .venv-experiments/bin/activate      # Windows PowerShell: .venv-experiments\Scripts\Activate.ps1
pip install -r experiments/requirements.txt
pip install --no-deps -e .
python experiments/run_experiments.py --workers 6 --out my-run      # about 20 minutes
python experiments/plot_results.py my-run
python experiments/summarize_results.py my-run --compare results
```

[`experiments/requirements.txt`](experiments/requirements.txt) pins every package. [`results/environment.json`](results/environment.json) records the reference environment: Python 3.13.7, NumPy 2.6.0 and OpenBLAS 0.3.34 on Windows 11, on an Intel processor. In that environment, repeated full runs gave identical values in every column except `seconds`.

**With another processor or other versions, expect different digits.** NumPy hands one step of the objective to a linear algebra library, OpenBLAS. Its rounding, around 1e-14, depends on its version and on the processor, and newer NumPy versions use it where older ones did not. A difference that small can still reorder two nearly equal individuals and send the GA down another path. The random numbers and the input data do not change.

| Compared with the published files | Result |
|---|---|
| Same versions and processor, Linux (WSL 2) with Python 3.12 | All 12,420 rows identical |
| Same processor, NumPy 2.3.2 (older OpenBLAS), full benchmark | GA results differ; its median ratio to the bound is 1.11 instead of 1.15 |
| Same versions, OpenBLAS told to use its code for older processors | GA runs differ on the three orders tried |

In the NumPy 2.3.2 run the main conclusion held: the GA was better with 20 executions, never won with 1,000, and local search usually matched or beat it in between. Replacing the OpenBLAS step with plain summation made both NumPy versions agree exactly on three test orders, which confirms the cause.

## Tests

```text
tests/test_properties.py          long chains of operators on sparse, dense and degenerate orders
tests/test_exact_oracle.py        25 tiny orders solved exactly by enumeration, with rational arithmetic
tests/test_input_contract.py      ambiguous or invalid input is refused
tests/test_execution_identity.py  execution ids leave the program exactly as they came in
tests/test_published_results.py   the tables above match the CSV files
tests/test_*.py                   operators, GA, baselines, bound and command line
```

The exact solver shares no code with the package. It checks the objective on every feasible matrix, the lower bound, and that no method reports a result better than the true optimum. It does not require the heuristics to find that optimum. [Continuous integration](.github/workflows/ci.yml) is set up for Windows and Linux with Python 3.10 and 3.13; the full benchmark is run by hand.

```text
src/execution_allocation/   problem, operators, GA, baselines, CSV and command line
experiments/                benchmark, figures, tables and pinned versions
examples/, results/         synthetic inputs and published outputs
docs/                       diagrams, with invented numbers
```

## Limitations

- **Synthetic data only.** Three orders per size say nothing about real market behaviour, and the settings were not re-tuned for them.
- **Tiny differences.** Even pro-rata rounding stayed below one tick (0.01) per share on average in every order. For many practical purposes that may be enough.
- **Not a fairness or compliance guarantee.** The objective gives a 500-share fund the same weight as a 21,000-share fund and does not limit the worst deviation. Real allocation policies involve rules that are not modelled here.
- **Narrow setting.** One asset, one side, no lot sizes or fees. This is a research prototype and has not been used in production.

Next steps I would consider: updating the objective only for the cells a move touches, starting from the pro-rata split, and comparing with integer programming on medium-sized orders.

## Origin and contributions

The challenge was to design one genetic algorithm able to divide the executions of any order among several funds, in whole shares, while keeping each fund's average price close to the order's. The formulation, constraints and method in this repository come from my solution.

| Original solution, developed for the challenge | Added afterwards, for this repository |
|---|---|
| Integer matrix model with exact execution and fund totals | Python package, command line interface and input validation |
| Objective: mean absolute deviation of fund average prices | Theoretical lower bound for judging solution quality |
| Feasible initialisation, cycle and 2×2 crossover, cycle mutation | Pro-rata and local search baselines |
| Guided candidate selection, adaptive mutation rate, elitism | Correction of the two issues below |
| Operator comparisons and hyperparameter tuning | Automated tests, including exact solutions of tiny orders |
| Parallel execution and independent validation of every solution | Synthetic data, new experiments, figures and this documentation |

**Corrections.** The search logic and all hyperparameters are otherwise those of the original.

- An operator-precedence error made the 2×2 crossover test the lowest bit of a difference instead of its sign, so it skipped every even surplus. Solutions were still valid.
- The reference price was always rounded to two decimals, which generally makes zero deviation unreachable. It now defaults to the unrounded VWAP, and `--reference-decimals 2` restores the rounding.

**Use of AI tools.** The left column is my work for the challenge. For the right column and the two corrections I used AI coding assistants. I set the goals and constraints and made the decisions on scope and publication. Claude Code did most of the refactoring, tests, baselines, experiments and documentation, and found the two issues. A separate review with Codex found gaps in input validation and reproducibility, which were then fixed. The operators and main loop are a restructured port of my original code.

**What is not included.** The challenge brief, the files supplied by the firm and anything computed from them are left out. All data, fund labels, order sizes and prices here are invented: [`data.py`](src/execution_allocation/data.py) draws them from standard random distributions with fixed seeds and reads no input file. They are not a sample, reconstruction or perturbation of the firm's data.

## Author

Julio Cesar Barros Menescal Carneiro, undergraduate in Electronic and Computer Engineering at UFRJ (Federal University of Rio de Janeiro).

All rights reserved.
