"""Toy adaptive neurons with bounded mutation."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, tanh
from random import Random
from typing import Callable, Mapping


Activation = Callable[[float], float]


def sigmoid(x: float) -> float:
    if x >= 0:
        z = exp(-x)
        return 1.0 / (1.0 + z)
    z = exp(x)
    return z / (1.0 + z)


def relu(x: float) -> float:
    return max(0.0, x)


ACTIVATIONS: dict[str, Activation] = {
    "linear": lambda x: x,
    "relu": relu,
    "sigmoid": sigmoid,
    "tanh": tanh,
}


@dataclass(frozen=True)
class MutatingNeuron:
    weights: Mapping[str, float]
    bias: float = 0.0
    activation: str = "tanh"

    def fire(self, inputs: Mapping[str, float]) -> float:
        fn = ACTIVATIONS[self.activation]
        total = self.bias + sum(float(inputs.get(key, 0.0)) * weight for key, weight in self.weights.items())
        return fn(total)

    def mutated(
        self,
        *,
        rng: Random | None = None,
        rate: float = 0.1,
        scale: float = 0.1,
        clamp: float = 10.0,
    ) -> "MutatingNeuron":
        if not 0.0 <= rate <= 1.0:
            raise ValueError("rate must be in [0, 1]")
        if scale < 0.0 or clamp <= 0.0:
            raise ValueError("scale must be non-negative and clamp must be positive")
        rng = rng or Random()
        weights = {}
        for key, value in self.weights.items():
            if rng.random() < rate:
                value += rng.gauss(0.0, scale)
            weights[key] = max(-clamp, min(clamp, value))
        bias = self.bias + (rng.gauss(0.0, scale) if rng.random() < rate else 0.0)
        return MutatingNeuron(weights, max(-clamp, min(clamp, bias)), self.activation)


class NeuronPopulation:
    """Keep top-scoring neurons and refill by mutation."""

    def __init__(self, neurons: list[MutatingNeuron], seed: int | None = None) -> None:
        if not neurons:
            raise ValueError("at least one neuron is required")
        self.neurons = list(neurons)
        self.random = Random(seed)

    def select(
        self,
        score: Callable[[MutatingNeuron], float],
        *,
        keep: int = 1,
        rate: float = 0.1,
        scale: float = 0.1,
    ) -> list[tuple[float, MutatingNeuron]]:
        if keep < 1:
            raise ValueError("keep must be >= 1")
        ranked = sorted(((score(neuron), neuron) for neuron in self.neurons), reverse=True, key=lambda item: item[0])
        elites = [neuron for _, neuron in ranked[: min(keep, len(ranked))]]
        next_neurons = list(elites)
        while len(next_neurons) < len(self.neurons):
            parent = self.random.choice(elites)
            next_neurons.append(parent.mutated(rng=self.random, rate=rate, scale=scale))
        self.neurons = next_neurons
        return ranked

