"""Experience replay buffer with uniform and prioritised sampling."""
from __future__ import annotations

from collections import deque, namedtuple
from typing import List

from .errors import ValidationError
from .rng import RNG
from .validation import ensure_int

Transition = namedtuple(
    "Transition", ["state", "action", "reward", "next_state", "done"]
)


class ReplayBuffer:
    def __init__(self, capacity: int = 10000, seed=None):
        self.capacity = ensure_int(capacity, "capacity", minimum=1)
        self.rng = RNG(seed)
        self._items = deque(maxlen=self.capacity)
        self._priorities = deque(maxlen=self.capacity)
        self.total_added = 0

    def add(self, state, action, reward, next_state, done, priority: float = 1.0):
        if priority < 0:
            raise ValidationError("priority must be >= 0")
        transition = Transition(state, action, float(reward), next_state, bool(done))
        self._items.append(transition)
        self._priorities.append(float(priority))
        self.total_added += 1
        return transition

    def extend(self, transitions):
        for t in transitions:
            self.add(t.state, t.action, t.reward, t.next_state, t.done)

    def sample(self, batch_size: int) -> List[Transition]:
        ensure_int(batch_size, "batch_size", minimum=1)
        if batch_size > len(self._items):
            raise ValidationError(
                f"cannot sample {batch_size} from buffer of size {len(self._items)}"
            )
        return self.rng.sample(list(self._items), batch_size)

    def sample_prioritised(self, batch_size: int) -> List[Transition]:
        ensure_int(batch_size, "batch_size", minimum=1)
        if not self._items:
            raise ValidationError("cannot sample from an empty buffer")
        weights = list(self._priorities)
        if sum(weights) <= 0:
            weights = [1.0] * len(weights)
        return self.rng.choices(list(self._items), weights=weights, k=batch_size)

    def latest(self, count: int = 1) -> List[Transition]:
        ensure_int(count, "count", minimum=1)
        return list(self._items)[-count:]

    def clear(self):
        self._items.clear()
        self._priorities.clear()

    def stats(self):
        rewards = [t.reward for t in self._items]
        return {
            "size": len(self._items),
            "capacity": self.capacity,
            "total_added": self.total_added,
            "mean_reward": sum(rewards) / len(rewards) if rewards else 0.0,
            "terminal_fraction": (
                sum(1 for t in self._items if t.done) / len(self._items)
                if self._items else 0.0
            ),
        }

    def __len__(self):
        return len(self._items)

    def __iter__(self):
        return iter(list(self._items))
