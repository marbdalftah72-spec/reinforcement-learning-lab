"""Decay schedules for exploration rates and learning rates."""
from __future__ import annotations

import math

from .validation import ensure_float, ensure_int, ensure_positive


class Schedule:
    name = "schedule"

    def value_at(self, step: int) -> float:
        raise NotImplementedError

    def __call__(self, step: int) -> float:
        return self.value_at(step)


class ConstantSchedule(Schedule):
    name = "constant"

    def __init__(self, value: float):
        self.value = ensure_float(value, "value")

    def value_at(self, step):
        ensure_int(step, "step", minimum=0)
        return self.value


class LinearDecaySchedule(Schedule):
    """Linearly interpolate from ``start`` to ``end`` over ``steps``."""

    name = "linear-decay"

    def __init__(self, start: float, end: float, steps: int):
        self.start = ensure_float(start, "start")
        self.end = ensure_float(end, "end")
        self.steps = ensure_int(steps, "steps", minimum=1)

    def value_at(self, step):
        ensure_int(step, "step", minimum=0)
        if step >= self.steps:
            return self.end
        fraction = step / self.steps
        return self.start + fraction * (self.end - self.start)


class ExponentialDecaySchedule(Schedule):
    name = "exponential-decay"

    def __init__(self, start: float, decay: float, minimum: float = 0.0):
        self.start = ensure_float(start, "start")
        self.decay = ensure_positive(decay, "decay")
        if self.decay > 1.0:
            from .errors import ValidationError
            raise ValidationError("decay must be <= 1")
        self.minimum = ensure_float(minimum, "minimum")

    def value_at(self, step):
        ensure_int(step, "step", minimum=0)
        return max(self.minimum, self.start * (self.decay ** step))


class StepDecaySchedule(Schedule):
    """Multiply by ``factor`` every ``period`` steps."""

    name = "step-decay"

    def __init__(self, start: float, factor: float = 0.5, period: int = 100,
                 minimum: float = 0.0):
        self.start = ensure_float(start, "start")
        self.factor = ensure_positive(factor, "factor")
        self.period = ensure_int(period, "period", minimum=1)
        self.minimum = ensure_float(minimum, "minimum")

    def value_at(self, step):
        ensure_int(step, "step", minimum=0)
        return max(self.minimum, self.start * (self.factor ** (step // self.period)))


class InverseTimeSchedule(Schedule):
    """``start / (1 + rate * step)`` — classic Robbins-Monro shape."""

    name = "inverse-time"

    def __init__(self, start: float = 1.0, rate: float = 0.01, minimum: float = 0.0):
        self.start = ensure_float(start, "start")
        self.rate = ensure_positive(rate, "rate")
        self.minimum = ensure_float(minimum, "minimum")

    def value_at(self, step):
        ensure_int(step, "step", minimum=0)
        return max(self.minimum, self.start / (1.0 + self.rate * step))


def epsilon_schedule(kind: str = "exponential", start: float = 1.0,
                     end: float = 0.01, steps: int = 500) -> Schedule:
    """Convenience factory used by the experiment runner and CLI."""
    if kind == "constant":
        return ConstantSchedule(start)
    if kind == "linear":
        return LinearDecaySchedule(start, end, steps)
    if kind == "exponential":
        decay = math.exp(math.log(max(end, 1e-9) / max(start, 1e-9)) / max(steps, 1))
        return ExponentialDecaySchedule(start, decay, minimum=end)
    if kind == "step":
        return StepDecaySchedule(start, 0.5, max(1, steps // 5), minimum=end)
    if kind == "inverse":
        return InverseTimeSchedule(start, 1.0 / max(steps, 1), minimum=end)
    from .errors import ValidationError
    raise ValidationError(f"unknown schedule kind {kind!r}")
