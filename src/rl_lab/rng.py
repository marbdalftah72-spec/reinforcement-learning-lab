"""Deterministic random-number wrapper.

Every subsystem takes an explicit seed so experiments are reproducible
byte-for-byte across runs and machines.
"""
from __future__ import annotations

import random
from typing import List, Sequence, TypeVar

from .errors import ValidationError
from .validation import ensure_int, ensure_seed

T = TypeVar("T")


class RNG:
    """Thin, validated wrapper around :class:`random.Random`."""

    def __init__(self, seed=None):
        self.seed = ensure_seed(seed)
        self._random = random.Random(self.seed)

    def reseed(self, seed):
        self.seed = ensure_seed(seed)
        self._random.seed(self.seed)
        return self

    def random(self) -> float:
        return self._random.random()

    def uniform(self, low: float, high: float) -> float:
        if low > high:
            raise ValidationError("low must be <= high")
        return self._random.uniform(low, high)

    def randint(self, low: int, high: int) -> int:
        """Inclusive on both ends, like ``random.randint``."""
        ensure_int(low, "low")
        ensure_int(high, "high")
        if low > high:
            raise ValidationError("low must be <= high")
        return self._random.randint(low, high)

    def randrange(self, stop: int) -> int:
        ensure_int(stop, "stop", minimum=1)
        return self._random.randrange(stop)

    def choice(self, items: Sequence[T]) -> T:
        if not items:
            raise ValidationError("choice needs at least one item")
        return self._random.choice(list(items))

    def choices(self, items: Sequence[T], weights: Sequence[float] = None, k: int = 1) -> List[T]:
        if not items:
            raise ValidationError("choices needs at least one item")
        ensure_int(k, "k", minimum=1)
        if weights is not None:
            if len(weights) != len(items):
                raise ValidationError("weights must match items in length")
            if any(w < 0 for w in weights) or sum(weights) <= 0:
                raise ValidationError("weights must be non-negative with positive sum")
        return self._random.choices(list(items), weights=weights, k=k)

    def shuffle(self, items: list) -> list:
        self._random.shuffle(items)
        return items

    def sample(self, items: Sequence[T], k: int) -> List[T]:
        ensure_int(k, "k", minimum=0)
        if k > len(items):
            raise ValidationError("sample size exceeds population")
        return self._random.sample(list(items), k)

    def gauss(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        if sigma < 0:
            raise ValidationError("sigma must be >= 0")
        return self._random.gauss(mu, sigma)

    def bernoulli(self, probability: float) -> bool:
        if not 0.0 <= probability <= 1.0:
            raise ValidationError("probability must be in [0, 1]")
        return self._random.random() < probability

    def fork(self, offset: int = 1) -> "RNG":
        """Derive a child RNG deterministically from this one."""
        base = self.seed if self.seed is not None else 0
        return RNG(base + ensure_int(offset, "offset"))
