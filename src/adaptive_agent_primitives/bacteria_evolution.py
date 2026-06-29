"""A compact population optimizer inspired by bacterial evolution."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import Callable, Iterable


Genome = tuple[float, ...]


@dataclass(frozen=True)
class Bacterium:
    genome: Genome
    fitness: float = 0.0


@dataclass(frozen=True)
class PopulationConfig:
    size: int = 32
    dimensions: int = 8
    mutation_rate: float = 0.15
    mutation_scale: float = 0.2
    elite_fraction: float = 0.25
    seed: int | None = None

    def validate(self) -> None:
        if self.size < 2:
            raise ValueError("size must be >= 2")
        if self.dimensions < 1:
            raise ValueError("dimensions must be >= 1")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be in [0, 1]")
        if self.mutation_scale < 0.0:
            raise ValueError("mutation_scale must be non-negative")
        if not 0.0 < self.elite_fraction <= 1.0:
            raise ValueError("elite_fraction must be in (0, 1]")


class BacteriaEvolution:
    """Small, deterministic population search when seeded."""

    def __init__(self, config: PopulationConfig = PopulationConfig()) -> None:
        config.validate()
        self.config = config
        self.random = Random(config.seed)
        self.population = self._initial_population()
        self.generation = 0

    def _initial_population(self) -> list[Bacterium]:
        return [
            Bacterium(
                tuple(self.random.uniform(-1.0, 1.0) for _ in range(self.config.dimensions))
            )
            for _ in range(self.config.size)
        ]

    def evaluate(self, fitness: Callable[[Genome], float]) -> list[Bacterium]:
        self.population = [
            Bacterium(item.genome, float(fitness(item.genome))) for item in self.population
        ]
        self.population.sort(key=lambda item: item.fitness, reverse=True)
        return self.population

    def recombine(self, left: Genome, right: Genome) -> Genome:
        return tuple(
            left[i] if self.random.random() < 0.5 else right[i]
            for i in range(self.config.dimensions)
        )

    def mutate(self, genome: Genome) -> Genome:
        out = []
        for value in genome:
            if self.random.random() < self.config.mutation_rate:
                value += self.random.gauss(0.0, self.config.mutation_scale)
            out.append(max(-10.0, min(10.0, value)))
        return tuple(out)

    def step(self, fitness: Callable[[Genome], float]) -> Bacterium:
        ranked = self.evaluate(fitness)
        elite_count = max(1, int(round(self.config.size * self.config.elite_fraction)))
        elites = ranked[:elite_count]
        next_population = list(elites)
        while len(next_population) < self.config.size:
            left = self.random.choice(elites).genome
            right = self.random.choice(ranked[: max(elite_count, 2)]).genome
            child = self.mutate(self.recombine(left, right))
            next_population.append(Bacterium(child))
        self.population = next_population
        self.generation += 1
        return elites[0]

    def run(self, fitness: Callable[[Genome], float], steps: int) -> Bacterium:
        if steps < 1:
            raise ValueError("steps must be positive")
        best = self.population[0]
        for _ in range(steps):
            best = self.step(fitness)
        return best

    @classmethod
    def from_genomes(
        cls,
        genomes: Iterable[Genome],
        *,
        mutation_rate: float = 0.15,
        mutation_scale: float = 0.2,
        seed: int | None = None,
    ) -> "BacteriaEvolution":
        genomes = tuple(tuple(float(value) for value in genome) for genome in genomes)
        if not genomes:
            raise ValueError("at least one genome is required")
        width = len(genomes[0])
        if any(len(genome) != width for genome in genomes):
            raise ValueError("all genomes must have the same length")
        config = PopulationConfig(
            size=len(genomes),
            dimensions=width,
            mutation_rate=mutation_rate,
            mutation_scale=mutation_scale,
            seed=seed,
        )
        engine = cls(config)
        engine.population = [Bacterium(genome) for genome in genomes]
        return engine

