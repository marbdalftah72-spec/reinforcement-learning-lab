"""Validation helpers shared by every subsystem.

All validators return the cleaned value so callers can write
``self.alpha = ensure_probability(alpha, "alpha")`` and get both
checking and normalisation in one line.
"""
from __future__ import annotations

import math
from typing import Iterable, List, Sequence

from .errors import ValidationError


def ensure_bool(value, name="value"):
    if not isinstance(value, bool):
        raise ValidationError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def ensure_int(value, name="value", minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{name} must be an int, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValidationError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValidationError(f"{name} must be <= {maximum}, got {value}")
    return value


def ensure_float(value, name="value", minimum=None, maximum=None, allow_inf=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be a number, got {value!r}")
    result = float(value)
    if math.isnan(result):
        raise ValidationError(f"{name} must not be NaN")
    if not allow_inf and math.isinf(result):
        raise ValidationError(f"{name} must be finite, got {value}")
    if minimum is not None and result < minimum:
        raise ValidationError(f"{name} must be >= {minimum}, got {result}")
    if maximum is not None and result > maximum:
        raise ValidationError(f"{name} must be <= {maximum}, got {result}")
    return result


def ensure_probability(value, name="value", inclusive=True):
    result = ensure_float(value, name)
    if inclusive:
        if not 0.0 <= result <= 1.0:
            raise ValidationError(f"{name} must be in [0, 1], got {result}")
    elif not 0.0 < result < 1.0:
        raise ValidationError(f"{name} must be in (0, 1), got {result}")
    return result


def ensure_positive(value, name="value"):
    result = ensure_float(value, name)
    if result <= 0:
        raise ValidationError(f"{name} must be > 0, got {result}")
    return result


def ensure_non_negative(value, name="value"):
    result = ensure_float(value, name)
    if result < 0:
        raise ValidationError(f"{name} must be >= 0, got {result}")
    return result


def ensure_gamma(value, name="gamma"):
    """Discount factor: [0, 1] is accepted, 1 means undiscounted."""
    return ensure_probability(value, name)


def ensure_seed(value, name="seed"):
    if value is None:
        return None
    return ensure_int(value, name)


def ensure_name(value, name="name"):
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{name} must be a non-empty string")
    cleaned = value.strip()
    if len(cleaned) > 120:
        raise ValidationError(f"{name} must be at most 120 characters")
    return cleaned


def ensure_sequence(value, name="value", min_length=0):
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValidationError(f"{name} must be a sequence, got {type(value).__name__}")
    if len(value) < min_length:
        raise ValidationError(f"{name} must contain at least {min_length} items")
    return list(value)


def ensure_float_list(value, name="value", min_length=0) -> List[float]:
    items = ensure_sequence(value, name, min_length)
    return [ensure_float(v, f"{name}[{i}]") for i, v in enumerate(items)]


def ensure_choice(value, choices: Iterable, name="value"):
    options = list(choices)
    if value not in options:
        raise ValidationError(f"{name} must be one of {options!r}, got {value!r}")
    return value


def ensure_coordinate(value, name="coordinate"):
    items = ensure_sequence(value, name, 2)
    if len(items) != 2:
        raise ValidationError(f"{name} must have exactly 2 components")
    return (ensure_int(items[0], f"{name}[0]"), ensure_int(items[1], f"{name}[1]"))
