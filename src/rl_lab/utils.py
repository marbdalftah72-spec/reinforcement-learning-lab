"""Small numeric utilities used across agents, policies and metrics."""
from __future__ import annotations

import math
from typing import List, Sequence

from .errors import ValidationError


def clamp(value, low, high):
    if low > high:
        raise ValidationError("low must be <= high")
    return max(low, min(high, value))


def argmax(values: Sequence[float]) -> int:
    if not values:
        raise ValidationError("argmax needs at least one value")
    best_index, best_value = 0, values[0]
    for i, v in enumerate(values[1:], start=1):
        if v > best_value:
            best_index, best_value = i, v
    return best_index


def argmin(values: Sequence[float]) -> int:
    if not values:
        raise ValidationError("argmin needs at least one value")
    best_index, best_value = 0, values[0]
    for i, v in enumerate(values[1:], start=1):
        if v < best_value:
            best_index, best_value = i, v
    return best_index


def softmax(values: Sequence[float], temperature: float = 1.0) -> List[float]:
    if not values:
        raise ValidationError("softmax needs at least one value")
    if temperature <= 0:
        raise ValidationError("temperature must be > 0")
    scaled = [v / temperature for v in values]
    peak = max(scaled)
    exps = [math.exp(v - peak) for v in scaled]
    total = sum(exps)
    return [e / total for e in exps]


def one_hot(index: int, size: int) -> List[float]:
    if size <= 0:
        raise ValidationError("size must be > 0")
    if not 0 <= index < size:
        raise ValidationError(f"index {index} out of range for size {size}")
    out = [0.0] * size
    out[index] = 1.0
    return out


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValidationError("mean needs at least one value")
    return sum(values) / len(values)


def variance(values: Sequence[float], sample: bool = False) -> float:
    if not values:
        raise ValidationError("variance needs at least one value")
    if sample and len(values) < 2:
        raise ValidationError("sample variance needs at least two values")
    m = mean(values)
    denom = len(values) - 1 if sample else len(values)
    return sum((v - m) ** 2 for v in values) / denom


def stddev(values: Sequence[float], sample: bool = False) -> float:
    return math.sqrt(variance(values, sample=sample))


def discounted_return(rewards: Sequence[float], gamma: float = 0.99) -> float:
    total, factor = 0.0, 1.0
    for r in rewards:
        total += factor * r
        factor *= gamma
    return total


def format_number(value, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def state_key(state) -> str:
    """Stable string key for a state, used in persistence."""
    if isinstance(state, tuple):
        return ",".join(str(p) for p in state)
    return str(state)


def parse_state_key(key: str):
    parts = key.split(",")
    parsed = []
    for part in parts:
        try:
            parsed.append(int(part))
        except ValueError:
            try:
                parsed.append(float(part))
            except ValueError:
                parsed.append(part)
    return tuple(parsed) if len(parsed) > 1 else parsed[0]
