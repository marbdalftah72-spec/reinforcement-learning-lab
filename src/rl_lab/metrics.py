"""Episode metrics, running statistics and learning-curve summaries."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Sequence

from .errors import ValidationError
from .utils import mean, stddev
from .validation import ensure_int


@dataclass
class EpisodeResult:
    episode: int
    total_reward: float
    length: int
    success: bool = False
    epsilon: float = 0.0
    mean_td_error: float = 0.0

    def to_dict(self):
        return asdict(self)


class RunningMean:
    """Welford's online algorithm for mean and variance."""

    def __init__(self):
        self.count = 0
        self._mean = 0.0
        self._m2 = 0.0
        self.minimum = None
        self.maximum = None

    def add(self, value: float):
        value = float(value)
        self.count += 1
        delta = value - self._mean
        self._mean += delta / self.count
        self._m2 += delta * (value - self._mean)
        self.minimum = value if self.minimum is None else min(self.minimum, value)
        self.maximum = value if self.maximum is None else max(self.maximum, value)
        return self

    def extend(self, values):
        for v in values:
            self.add(v)
        return self

    @property
    def mean(self) -> float:
        return self._mean if self.count else 0.0

    @property
    def variance(self) -> float:
        return self._m2 / self.count if self.count else 0.0

    @property
    def stddev(self) -> float:
        return math.sqrt(self.variance)

    def summary(self) -> Dict:
        return {
            "count": self.count,
            "mean": self.mean,
            "stddev": self.stddev,
            "min": self.minimum if self.minimum is not None else 0.0,
            "max": self.maximum if self.maximum is not None else 0.0,
        }


def moving_average(values: Sequence[float], window: int = 10) -> List[float]:
    ensure_int(window, "window", minimum=1)
    out = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        out.append(mean(list(values[start:i + 1])))
    return out


def success_rate(results: Sequence[EpisodeResult]) -> float:
    if not results:
        return 0.0
    return sum(1 for r in results if r.success) / len(results)


def summarise_rewards(rewards: Sequence[float]) -> Dict:
    if not rewards:
        raise ValidationError("cannot summarise an empty reward list")
    values = [float(r) for r in rewards]
    return {
        "count": len(values),
        "total": sum(values),
        "mean": mean(values),
        "stddev": stddev(values),
        "min": min(values),
        "max": max(values),
        "last": values[-1],
        "best_episode": max(range(len(values)), key=lambda i: values[i]),
    }


def summarise_episodes(results: Sequence[EpisodeResult], tail: int = 50) -> Dict:
    if not results:
        raise ValidationError("cannot summarise zero episodes")
    ensure_int(tail, "tail", minimum=1)
    rewards = [r.total_reward for r in results]
    lengths = [r.length for r in results]
    tail_rewards = rewards[-tail:]
    first_rewards = rewards[:tail]
    return {
        "episodes": len(results),
        "mean_reward": mean(rewards),
        "stddev_reward": stddev(rewards),
        "min_reward": min(rewards),
        "max_reward": max(rewards),
        "mean_length": mean([float(x) for x in lengths]),
        "success_rate": success_rate(results),
        "first_window_mean": mean(first_rewards),
        "last_window_mean": mean(tail_rewards),
        "improvement": mean(tail_rewards) - mean(first_rewards),
        "total_steps": sum(lengths),
    }


def cumulative_regret(regrets: Sequence[float]) -> List[float]:
    out, total = [], 0.0
    for r in regrets:
        total += float(r)
        out.append(total)
    return out


def area_under_curve(values: Sequence[float]) -> float:
    """Trapezoidal area; a compact way to compare learning speed."""
    if len(values) < 2:
        return float(values[0]) if values else 0.0
    return sum((values[i] + values[i + 1]) / 2.0 for i in range(len(values) - 1))


@dataclass
class TrainingHistory:
    episodes: List[EpisodeResult] = field(default_factory=list)

    def add(self, result: EpisodeResult):
        self.episodes.append(result)
        return result

    @property
    def rewards(self) -> List[float]:
        return [e.total_reward for e in self.episodes]

    def summary(self, tail: int = 50) -> Dict:
        return summarise_episodes(self.episodes, tail=tail)

    def to_dict(self):
        return {"episodes": [e.to_dict() for e in self.episodes],
                "summary": self.summary() if self.episodes else {}}
