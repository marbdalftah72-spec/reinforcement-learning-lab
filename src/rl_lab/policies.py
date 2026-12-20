"""Action-selection policies over a vector of action values."""
from __future__ import annotations

from typing import List, Sequence

from .rng import RNG
from .utils import argmax, softmax
from .validation import ensure_positive, ensure_probability


class Policy:
    name = "policy"

    def probabilities(self, values: Sequence[float]) -> List[float]:
        raise NotImplementedError

    def select(self, values: Sequence[float], rng: RNG = None) -> int:
        rng = rng or RNG()
        probs = self.probabilities(values)
        return rng.choices(list(range(len(values))), weights=probs, k=1)[0]


class GreedyPolicy(Policy):
    name = "greedy"

    def probabilities(self, values):
        probs = [0.0] * len(values)
        probs[argmax(values)] = 1.0
        return probs

    def select(self, values, rng=None):
        return argmax(values)


class EpsilonGreedyPolicy(Policy):
    name = "epsilon-greedy"

    def __init__(self, epsilon: float = 0.1):
        self.epsilon = ensure_probability(epsilon, "epsilon")

    def probabilities(self, values):
        n = len(values)
        probs = [self.epsilon / n] * n
        probs[argmax(values)] += 1.0 - self.epsilon
        return probs

    def select(self, values, rng=None):
        rng = rng or RNG()
        if rng.bernoulli(self.epsilon):
            return rng.randrange(len(values))
        return argmax(values)


class SoftmaxPolicy(Policy):
    name = "softmax"

    def __init__(self, temperature: float = 1.0):
        self.temperature = ensure_positive(temperature, "temperature")

    def probabilities(self, values):
        return softmax(list(values), self.temperature)


class RandomPolicy(Policy):
    name = "random"

    def probabilities(self, values):
        return [1.0 / len(values)] * len(values)

    def select(self, values, rng=None):
        return (rng or RNG()).randrange(len(values))


POLICIES = {
    "greedy": GreedyPolicy,
    "epsilon-greedy": EpsilonGreedyPolicy,
    "softmax": SoftmaxPolicy,
    "random": RandomPolicy,
}
