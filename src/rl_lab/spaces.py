"""Action and observation spaces: Discrete, Box and MultiDiscrete."""
from __future__ import annotations

from typing import List, Sequence

from .errors import ValidationError
from .rng import RNG
from .validation import ensure_float_list, ensure_int


class Space:
    def sample(self, rng: RNG = None):
        raise NotImplementedError

    def contains(self, value) -> bool:
        raise NotImplementedError

    def __contains__(self, value):
        return self.contains(value)


class Discrete(Space):
    """Integers ``0 .. n-1`` — the action space of most tabular envs."""

    def __init__(self, n: int):
        self.n = ensure_int(n, "n", minimum=1)

    def sample(self, rng: RNG = None) -> int:
        return (rng or RNG()).randrange(self.n)

    def contains(self, value) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < self.n

    def to_list(self) -> List[int]:
        return list(range(self.n))

    def __repr__(self):
        return f"Discrete({self.n})"

    def __eq__(self, other):
        return isinstance(other, Discrete) and self.n == other.n


class Box(Space):
    """A bounded vector space with per-dimension low/high bounds."""

    def __init__(self, low: Sequence[float], high: Sequence[float]):
        self.low = ensure_float_list(low, "low", min_length=1)
        self.high = ensure_float_list(high, "high", min_length=1)
        if len(self.low) != len(self.high):
            raise ValidationError("low and high must have the same length")
        for lo, hi in zip(self.low, self.high):
            if lo > hi:
                raise ValidationError("each low bound must be <= its high bound")
        self.shape = (len(self.low),)

    def sample(self, rng: RNG = None) -> List[float]:
        rng = rng or RNG()
        return [rng.uniform(lo, hi) for lo, hi in zip(self.low, self.high)]

    def contains(self, value) -> bool:
        if not isinstance(value, (list, tuple)) or len(value) != len(self.low):
            return False
        return all(
            isinstance(v, (int, float)) and lo <= v <= hi
            for v, lo, hi in zip(value, self.low, self.high)
        )

    def clip(self, value: Sequence[float]) -> List[float]:
        if len(value) != len(self.low):
            raise ValidationError("value length must match box dimension")
        return [max(lo, min(hi, float(v))) for v, lo, hi in zip(value, self.low, self.high)]

    def __repr__(self):
        return f"Box(low={self.low}, high={self.high})"


class MultiDiscrete(Space):
    """A tuple of discrete choices, e.g. ``MultiDiscrete([3, 4])``."""

    def __init__(self, counts: Sequence[int]):
        if not counts:
            raise ValidationError("counts must not be empty")
        self.counts = [ensure_int(c, f"counts[{i}]", minimum=1) for i, c in enumerate(counts)]

    @property
    def size(self) -> int:
        total = 1
        for c in self.counts:
            total *= c
        return total

    def sample(self, rng: RNG = None):
        rng = rng or RNG()
        return tuple(rng.randrange(c) for c in self.counts)

    def contains(self, value) -> bool:
        if not isinstance(value, (list, tuple)) or len(value) != len(self.counts):
            return False
        return all(
            isinstance(v, int) and 0 <= v < c for v, c in zip(value, self.counts)
        )

    def __repr__(self):
        return f"MultiDiscrete({self.counts})"
