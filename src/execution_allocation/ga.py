"""Generational genetic algorithm with elitism and adaptive mutation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .operators import (
    guided_cycle_crossover,
    guided_cycle_mutation,
    random_allocation,
    swap_2x2_crossover,
    tournament,
)
from .problem import Scenario, assert_feasible, fitness, population_fitness, require_integer


@dataclass(frozen=True)
class GAConfig:
    """Hyperparameters. Defaults are those selected in the original tuning study."""

    population_size: int = 50
    generations: int = 200
    elitism: int = 1
    tournament_size: int = 3
    guided_crossover_probability: float = 0.90
    crossover_samples: int = 8
    mutation_samples: int = 8
    mutation_top_n: int = 2

    def __post_init__(self) -> None:
        require_integer(self.population_size, "population_size", 2)
        require_integer(self.generations, "generations", 0)
        if require_integer(self.elitism, "elitism", 0) >= self.population_size:
            raise ValueError("elitism must be smaller than population_size")
        for name in ("tournament_size", "crossover_samples", "mutation_samples", "mutation_top_n"):
            require_integer(getattr(self, name), name, 1)
        if not 0.0 <= self.guided_crossover_probability <= 1.0:
            raise ValueError("guided_crossover_probability must be in [0, 1]")


@dataclass(frozen=True)
class GAResult:
    allocation: np.ndarray
    fitness: float
    best_generation: int
    evaluations: int
    history: list[dict[str, float]]


def diversity(population: list[np.ndarray]) -> float:
    """Mean fraction of cells that differ from the best individual (index 0)."""
    return float(np.mean([np.mean(other != population[0]) for other in population[1:]]))


def mutation_rate(current_diversity: float, stagnation: int) -> float:
    """Mutate more when the population has converged or stopped improving."""
    if current_diversity > 0.55:
        rate = 0.15
    elif current_diversity > 0.30:
        rate = 0.25
    else:
        rate = 0.45
    return max(rate, 0.55) if stagnation >= 12 else rate


def run_ga(scenario: Scenario, config: GAConfig | None = None, seed: int = 42) -> GAResult:
    """Run the GA for one scenario. The result is a pure function of the arguments."""
    config = config or GAConfig()
    seed = require_integer(seed, "seed", 0)
    # Independent streams per stage. 99173 and the six children are kept from the
    # original challenge solution so that its random sequences are reproduced.
    children = np.random.SeedSequence([seed, scenario.scenario_id, 99173]).spawn(6)
    rng_init, rng_select, rng_cross, rng_mutate = map(np.random.default_rng, children[:4])

    evaluations = 0

    def evaluate(allocation: np.ndarray) -> float:
        nonlocal evaluations
        evaluations += 1
        return fitness(allocation, scenario)

    def rank(individuals: list[np.ndarray]) -> tuple[list[np.ndarray], np.ndarray]:
        nonlocal evaluations
        evaluations += len(individuals)
        values = population_fitness(individuals, scenario)
        order = np.argsort(values)
        return [individuals[i] for i in order], values[order]

    population, values = rank(
        [random_allocation(scenario, rng_init) for _ in range(config.population_size)]
    )
    best, best_fitness, best_generation, stagnation = population[0], float(values[0]), 0, 0
    current_diversity = diversity(population)

    def snapshot(generation: int, rate: float) -> dict[str, float]:
        return {
            "generation": generation,
            "best_fitness": best_fitness,
            "mean_fitness": float(np.mean(values)),
            "diversity": current_diversity,
            "mutation_rate": rate,
        }

    history = [snapshot(0, float("nan"))]
    for generation in range(1, config.generations + 1):
        rate = mutation_rate(current_diversity, stagnation)
        offspring = population[: config.elitism]
        while len(offspring) < config.population_size:
            parent1 = population[tournament(values, rng_select, config.tournament_size)]
            parent2 = population[tournament(values, rng_select, config.tournament_size)]
            if rng_cross.random() < config.guided_crossover_probability:
                child = guided_cycle_crossover(
                    parent1, parent2, rng_cross, evaluate, config.crossover_samples
                )
            else:
                child = swap_2x2_crossover(parent1, parent2, rng_cross)
            if rng_mutate.random() < rate:
                child = guided_cycle_mutation(
                    child, rng_mutate, evaluate, config.mutation_samples, config.mutation_top_n
                )
            assert_feasible(child, scenario)
            offspring.append(child)

        population, values = rank(offspring)
        current_diversity = diversity(population)
        if values[0] < best_fitness - 1e-15:
            best, best_fitness, best_generation = population[0], float(values[0]), generation
            stagnation = 0
        else:
            stagnation += 1
        history.append(snapshot(generation, rate))

    return GAResult(best.copy(), best_fitness, best_generation, evaluations, history)
