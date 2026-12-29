import numpy as np
import pytest

from execution_allocation import (
    GAConfig,
    build_scenario,
    fitness,
    local_search,
    pro_rata_allocation,
    run_ga,
    tick_lower_bound,
)
from execution_allocation.data import SYNTHETIC_TICK, synthetic_scenario
from execution_allocation.ga import diversity, mutation_rate
from execution_allocation.problem import assert_feasible, population_fitness

SMALL = GAConfig(population_size=12, generations=15)


def test_ga_is_deterministic_and_seed_dependent():
    scenario = synthetic_scenario(20, "uniform")
    first, second = run_ga(scenario, SMALL, 1), run_ga(scenario, SMALL, 1)
    assert np.array_equal(first.allocation, second.allocation)
    np.testing.assert_equal(first.history, second.history)
    assert not np.array_equal(first.allocation, run_ga(scenario, SMALL, 2).allocation)


@pytest.mark.parametrize("size", [1, 2, 20])
def test_ga_result_is_feasible_and_consistent(size):
    scenario = synthetic_scenario(size, "random_walk")
    result = run_ga(scenario, SMALL)
    assert_feasible(result.allocation, scenario)
    assert result.fitness == pytest.approx(fitness(result.allocation, scenario), abs=1e-12)
    assert len(result.history) == SMALL.generations + 1
    best = [point["best_fitness"] for point in result.history]
    assert best == sorted(best, reverse=True)
    assert best[result.best_generation] == result.fitness
    assert result.fitness >= tick_lower_bound(scenario, SYNTHETIC_TICK) - 1e-12


def test_ga_keeps_its_elite_and_improves(monkeypatch):
    # Unguided operators often make children worse, so losing the elite would show.
    config = GAConfig(
        population_size=6,
        generations=60,
        guided_crossover_probability=0.0,
        mutation_samples=1,
        mutation_top_n=1,
    )
    minima = []

    def spy(population, scenario):
        values = population_fitness(population, scenario)
        minima.append(values.min())
        return values

    monkeypatch.setattr("execution_allocation.ga.population_fitness", spy)
    result = run_ga(synthetic_scenario(20, "uniform"), config)
    # Elitism: the best of each generation is never worse than the previous one.
    assert max(np.diff(minima)) <= 1e-12
    assert [p["best_fitness"] for p in result.history] == pytest.approx(minima, abs=1e-12)
    assert result.fitness < 0.2 * minima[0]


def test_zero_generations_returns_the_best_initial_individual():
    result = run_ga(synthetic_scenario(20, "uniform"), GAConfig(generations=0))
    assert result.best_generation == 0
    assert result.evaluations == GAConfig.population_size


def test_mutation_schedule():
    assert [mutation_rate(d, 0) for d in (0.6, 0.55, 0.3)] == [0.15, 0.25, 0.45]
    assert mutation_rate(0.9, 11) == 0.15
    assert mutation_rate(0.9, 12) == 0.55


def test_diversity_is_measured_against_the_best_individual():
    best = np.zeros((2, 2), dtype=int)
    assert diversity([best, best]) == 0.0
    assert diversity([best, np.eye(2, dtype=int), best]) == 0.25


@pytest.mark.parametrize(
    "arguments",
    [
        {"population_size": 1},
        {"elitism": 50},
        {"generations": -1},
        {"tournament_size": 0},
        {"guided_crossover_probability": 1.1},
    ],
)
def test_invalid_configuration(arguments):
    with pytest.raises(ValueError):
        GAConfig(**arguments)


@pytest.mark.parametrize("size", [1, 5, 40, 200])
def test_baselines_are_feasible(size):
    scenario = synthetic_scenario(size, "normal")
    pro_rata = pro_rata_allocation(scenario)
    assert_feasible(pro_rata, scenario)
    allocation, value = local_search(scenario, 200, start=pro_rata)
    assert_feasible(allocation, scenario)
    assert value <= fitness(pro_rata, scenario)


def test_pro_rata_is_exact_when_divisible():
    scenario = build_scenario([10, 20], [1.0, 2.0], [15, 15])
    assert pro_rata_allocation(scenario).tolist() == [[5, 5], [10, 10]]
