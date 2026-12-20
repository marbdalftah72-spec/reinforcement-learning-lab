"""Environments: grid worlds, cliff walking, bandits and more.

Every environment follows the same contract:

>>> env = GridWorld()
>>> state = env.reset(seed=7)
>>> next_state, reward, done, info = env.step(1)

Actions for grid-like environments: 0=up, 1=right, 2=down, 3=left.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

from .errors import EnvironmentError
from .rng import RNG
from .spaces import Discrete
from .validation import ensure_coordinate, ensure_float, ensure_float_list, ensure_int

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
_DELTAS = {UP: (0, -1), RIGHT: (1, 0), DOWN: (0, 1), LEFT: (-1, 0)}


class Env:
    """Base class. Subclasses implement ``reset`` and ``step``."""

    name = "env"
    action_space = Discrete(4)

    def __init__(self, seed=None, max_steps: int = 200):
        self.rng = RNG(seed)
        self.max_steps = ensure_int(max_steps, "max_steps", minimum=1)
        self.steps = 0
        self.done = False
        self.state = None

    def reset(self, seed=None):
        if seed is not None:
            self.rng.reseed(seed)
        self.steps = 0
        self.done = False
        return self.state

    def step(self, action):
        raise NotImplementedError

    def _check_action(self, action):
        if self.done:
            raise EnvironmentError(f"{self.name}: episode is done; call reset() first")
        if not self.action_space.contains(action):
            raise EnvironmentError(
                f"{self.name}: action {action!r} not in {self.action_space!r}"
            )

    def _tick(self):
        self.steps += 1
        return self.steps >= self.max_steps

    def render(self) -> str:
        return f"{self.name} state={self.state} steps={self.steps} done={self.done}"


class GridWorld(Env):
    """Rectangular grid; reach the goal, avoid walls, pay a step cost."""

    name = "gridworld"

    def __init__(self, width=5, height=5, start=(0, 0), goal=None, walls=(),
                 step_reward=-0.1, goal_reward=10.0, wall_reward=-1.0,
                 max_steps=200, seed=None, slip=0.0):
        super().__init__(seed=seed, max_steps=max_steps)
        self.width = ensure_int(width, "width", minimum=2)
        self.height = ensure_int(height, "height", minimum=2)
        self.start = ensure_coordinate(start, "start")
        self.goal = ensure_coordinate(goal, "goal") if goal is not None else (self.width - 1, self.height - 1)
        self.walls = {ensure_coordinate(w, "wall") for w in walls}
        self.step_reward = ensure_float(step_reward, "step_reward")
        self.goal_reward = ensure_float(goal_reward, "goal_reward")
        self.wall_reward = ensure_float(wall_reward, "wall_reward")
        if not 0.0 <= slip <= 1.0:
            raise EnvironmentError("slip must be in [0, 1]")
        self.slip = float(slip)
        for label, cell in (("start", self.start), ("goal", self.goal)):
            if not self._inside(cell):
                raise EnvironmentError(f"{label} {cell} is outside the grid")
            if cell in self.walls:
                raise EnvironmentError(f"{label} {cell} is inside a wall")
        if self.start == self.goal:
            raise EnvironmentError("start and goal must differ")
        self.state = self.start

    def _inside(self, cell):
        x, y = cell
        return 0 <= x < self.width and 0 <= y < self.height

    def reset(self, seed=None):
        super().reset(seed)
        self.state = self.start
        return self.state

    def step(self, action):
        self._check_action(action)
        executed = action
        if self.slip and self.rng.bernoulli(self.slip):
            executed = self.rng.choice([a for a in range(4) if a != action])
        dx, dy = _DELTAS[executed]
        candidate = (self.state[0] + dx, self.state[1] + dy)
        reward, hit_wall = self.step_reward, False
        if not self._inside(candidate) or candidate in self.walls:
            hit_wall, reward = True, self.wall_reward
        else:
            self.state = candidate
        reached = self.state == self.goal
        if reached:
            reward = self.goal_reward
        truncated = self._tick()
        self.done = reached or truncated
        info = {"reached_goal": reached, "hit_wall": hit_wall,
                "truncated": truncated and not reached, "executed_action": executed}
        return self.state, reward, self.done, info

    def render(self) -> str:
        rows = []
        for y in range(self.height):
            row = ""
            for x in range(self.width):
                cell = (x, y)
                if cell == self.state:
                    row += "A"
                elif cell == self.goal:
                    row += "G"
                elif cell in self.walls:
                    row += "#"
                elif cell == self.start:
                    row += "S"
                else:
                    row += "."
            rows.append(row)
        return "\n".join(rows)


class LineWorld(Env):
    """One-dimensional corridor; action 0 = left, 1 = right."""

    name = "lineworld"
    action_space = Discrete(2)

    def __init__(self, length=7, start=0, goal=None, max_steps=100, seed=None):
        super().__init__(seed=seed, max_steps=max_steps)
        self.length = ensure_int(length, "length", minimum=2)
        self.start = ensure_int(start, "start", minimum=0, maximum=self.length - 1)
        self.goal = self.length - 1 if goal is None else ensure_int(
            goal, "goal", minimum=0, maximum=self.length - 1)
        if self.start == self.goal:
            raise EnvironmentError("start and goal must differ")
        self.state = self.start

    def reset(self, seed=None):
        super().reset(seed)
        self.state = self.start
        return self.state

    def step(self, action):
        self._check_action(action)
        delta = 1 if action == 1 else -1
        self.state = max(0, min(self.length - 1, self.state + delta))
        reached = self.state == self.goal
        reward = 10.0 if reached else -0.1
        truncated = self._tick()
        self.done = reached or truncated
        return self.state, reward, self.done, {"reached_goal": reached, "truncated": truncated and not reached}

    def render(self) -> str:
        cells = ["." for _ in range(self.length)]
        cells[self.goal] = "G"
        cells[self.state] = "A"
        return "".join(cells)


class CliffWalking(Env):
    """Classic cliff: the bottom row between start and goal is deadly."""

    name = "cliff-walking"

    def __init__(self, width=12, height=4, max_steps=200, seed=None):
        super().__init__(seed=seed, max_steps=max_steps)
        self.width = ensure_int(width, "width", minimum=3)
        self.height = ensure_int(height, "height", minimum=2)
        self.start = (0, self.height - 1)
        self.goal = (self.width - 1, self.height - 1)
        self.cliff = {(x, self.height - 1) for x in range(1, self.width - 1)}
        self.state = self.start

    def reset(self, seed=None):
        super().reset(seed)
        self.state = self.start
        return self.state

    def step(self, action):
        self._check_action(action)
        dx, dy = _DELTAS[action]
        candidate = (self.state[0] + dx, self.state[1] + dy)
        if 0 <= candidate[0] < self.width and 0 <= candidate[1] < self.height:
            self.state = candidate
        fell = self.state in self.cliff
        reached = self.state == self.goal
        if fell:
            reward, self.state = -100.0, self.start
        elif reached:
            reward = 0.0
        else:
            reward = -1.0
        truncated = self._tick()
        self.done = reached or truncated
        return self.state, reward, self.done, {"fell": fell, "reached_goal": reached,
                                                "truncated": truncated and not reached}


class FrozenLakeLite(Env):
    """Slippery grid from a text map: S start, F frozen, H hole, G goal."""

    name = "frozen-lake"

    def __init__(self, layout=None, slip=0.2, max_steps=100, seed=None):
        super().__init__(seed=seed, max_steps=max_steps)
        rows = list(layout) if layout is not None else ["SFFF", "FHFH", "FFFH", "HFFG"]
        if not rows or len({len(r) for r in rows}) != 1:
            raise EnvironmentError("layout rows must be non-empty and equal length")
        self.layout = rows
        self.height, self.width = len(rows), len(rows[0])
        self.start = self.goal = None
        self.holes = set()
        for y, row in enumerate(rows):
            for x, ch in enumerate(row):
                if ch == "S":
                    self.start = (x, y)
                elif ch == "G":
                    self.goal = (x, y)
                elif ch == "H":
                    self.holes.add((x, y))
                elif ch != "F":
                    raise EnvironmentError(f"unknown layout symbol {ch!r}")
        if self.start is None or self.goal is None:
            raise EnvironmentError("layout needs one S and one G")
        if not 0.0 <= slip <= 1.0:
            raise EnvironmentError("slip must be in [0, 1]")
        self.slip = float(slip)
        self.state = self.start

    def reset(self, seed=None):
        super().reset(seed)
        self.state = self.start
        return self.state

    def step(self, action):
        self._check_action(action)
        executed = action
        if self.slip and self.rng.bernoulli(self.slip):
            executed = self.rng.choice([(action - 1) % 4, (action + 1) % 4])
        dx, dy = _DELTAS[executed]
        candidate = (self.state[0] + dx, self.state[1] + dy)
        if 0 <= candidate[0] < self.width and 0 <= candidate[1] < self.height:
            self.state = candidate
        in_hole = self.state in self.holes
        reached = self.state == self.goal
        reward = 1.0 if reached else 0.0
        truncated = self._tick()
        self.done = reached or in_hole or truncated
        return self.state, reward, self.done, {"reached_goal": reached, "in_hole": in_hole,
                                                "truncated": truncated and not (reached or in_hole)}


class MultiArmedBandit(Env):
    """Stateless bandit: each arm pays a Gaussian reward around its mean."""

    name = "bandit"

    def __init__(self, means=(0.2, 0.5, 0.9, 0.4), std=1.0, max_steps=1000, seed=None):
        super().__init__(seed=seed, max_steps=max_steps)
        self.means = ensure_float_list(list(means), "means", min_length=1)
        self.std = ensure_float(std, "std", minimum=0.0)
        self.action_space = Discrete(len(self.means))
        self.state = 0
        self.pulls: List[int] = [0] * len(self.means)

    @property
    def best_arm(self) -> int:
        return max(range(len(self.means)), key=lambda i: self.means[i])

    @property
    def best_mean(self) -> float:
        return max(self.means)

    def reset(self, seed=None):
        super().reset(seed)
        self.state = 0
        self.pulls = [0] * len(self.means)
        return self.state

    def step(self, action):
        self._check_action(action)
        self.pulls[action] += 1
        reward = self.rng.gauss(self.means[action], self.std)
        truncated = self._tick()
        self.done = truncated
        info = {"arm": action, "regret": self.best_mean - self.means[action],
                "optimal": action == self.best_arm}
        return self.state, reward, self.done, info


class TaxiLite(Env):
    """Pick up a passenger and drop them at the depot on a small grid.

    State is ``(x, y, carrying)``; actions 0-3 move, 4 = pickup/drop.
    """

    name = "taxi-lite"
    action_space = Discrete(5)

    def __init__(self, width=4, height=4, passenger=(0, 3), depot=(3, 0),
                 start=(0, 0), max_steps=200, seed=None):
        super().__init__(seed=seed, max_steps=max_steps)
        self.width = ensure_int(width, "width", minimum=2)
        self.height = ensure_int(height, "height", minimum=2)
        self.passenger = ensure_coordinate(passenger, "passenger")
        self.depot = ensure_coordinate(depot, "depot")
        self.start = ensure_coordinate(start, "start")
        self._carrying = False
        self._pos = self.start
        self.state = (self.start[0], self.start[1], 0)

    def reset(self, seed=None):
        super().reset(seed)
        self._carrying = False
        self._pos = self.start
        self.state = (self.start[0], self.start[1], 0)
        return self.state

    def step(self, action):
        self._check_action(action)
        reward, delivered, event = -0.1, False, "move"
        if action in _DELTAS:
            dx, dy = _DELTAS[action]
            candidate = (self._pos[0] + dx, self._pos[1] + dy)
            if 0 <= candidate[0] < self.width and 0 <= candidate[1] < self.height:
                self._pos = candidate
        elif action == 4:
            if not self._carrying and self._pos == self.passenger:
                self._carrying, reward, event = True, 1.0, "pickup"
            elif self._carrying and self._pos == self.depot:
                self._carrying, reward, event, delivered = False, 10.0, "dropoff", True
            else:
                reward, event = -1.0, "invalid-interact"
        self.state = (self._pos[0], self._pos[1], 1 if self._carrying else 0)
        truncated = self._tick()
        self.done = delivered or truncated
        return self.state, reward, self.done, {"event": event, "delivered": delivered,
                                                "truncated": truncated and not delivered}


ENVIRONMENTS: Dict[str, type] = {
    "gridworld": GridWorld,
    "lineworld": LineWorld,
    "cliff-walking": CliffWalking,
    "frozen-lake": FrozenLakeLite,
    "bandit": MultiArmedBandit,
    "taxi-lite": TaxiLite,
}


def make_env(name: str, **kwargs) -> Env:
    try:
        cls = ENVIRONMENTS[name]
    except KeyError:
        raise EnvironmentError(
            f"unknown environment {name!r}; available: {sorted(ENVIRONMENTS)}"
        ) from None
    return cls(**kwargs)


def list_envs() -> List[str]:
    return sorted(ENVIRONMENTS)
