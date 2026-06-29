"""Reward-modulated toy neurons with eligibility traces."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import tanh
from typing import Mapping


@dataclass
class RewardNeuron:
    weights: dict[str, float]
    bias: float = 0.0
    trace_decay: float = 0.9
    traces: dict[str, float] = field(default_factory=dict)

    def value(self, inputs: Mapping[str, float]) -> float:
        total = self.bias + sum(float(inputs.get(key, 0.0)) * weight for key, weight in self.weights.items())
        return tanh(total)

    def update(
        self,
        inputs: Mapping[str, float],
        *,
        reward: float,
        next_value: float = 0.0,
        discount: float = 0.95,
        learning_rate: float = 0.05,
    ) -> float:
        if not 0.0 <= discount <= 1.0:
            raise ValueError("discount must be in [0, 1]")
        if learning_rate < 0.0:
            raise ValueError("learning_rate must be non-negative")
        prediction = self.value(inputs)
        error = float(reward) + discount * float(next_value) - prediction
        for key, value in inputs.items():
            old_trace = self.traces.get(key, 0.0) * self.trace_decay
            self.traces[key] = old_trace + float(value)
            self.weights[key] = self.weights.get(key, 0.0) + learning_rate * error * self.traces[key]
        self.bias += learning_rate * error
        return error


class DopamineLayer:
    """A list of reward-modulated neurons updated together."""

    def __init__(self, neurons: list[RewardNeuron]) -> None:
        if not neurons:
            raise ValueError("at least one neuron is required")
        self.neurons = neurons

    def values(self, inputs: Mapping[str, float]) -> list[float]:
        return [neuron.value(inputs) for neuron in self.neurons]

    def update(
        self,
        inputs: Mapping[str, float],
        *,
        reward: float,
        next_values: list[float] | None = None,
        discount: float = 0.95,
        learning_rate: float = 0.05,
    ) -> list[float]:
        if next_values is None:
            next_values = [0.0] * len(self.neurons)
        if len(next_values) != len(self.neurons):
            raise ValueError("next_values length must match neuron count")
        return [
            neuron.update(
                inputs,
                reward=reward,
                next_value=next,
                discount=discount,
                learning_rate=learning_rate,
            )
            for neuron, next in zip(self.neurons, next_values)
        ]

