"""Tabular agents: Q-learning, SARSA, Expected SARSA, Dyna-Q, Monte Carlo.

All agents share one interface so the trainer, evaluator, experiment
runner and API can treat them interchangeably:

* ``act(state, explore=True) -> action``
* ``update(state, action, reward, next_state, done, next_action=None)``
* ``q_values(state)``, ``greedy_action(state)``, ``value(state)``
* ``to_dict()`` / ``from_dict()`` for persistence
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

from .errors import AgentError
from .rng import RNG
from .utils import argmax, parse_state_key, state_key
from .validation import ensure_gamma, ensure_int, ensure_probability


class TabularAgent:
    name = "tabular"

    def __init__(self, n_actions: int, alpha: float = 0.1, gamma: float = 0.99,
                 epsilon: float = 0.1, seed=None, initial_value: float = 0.0):
        self.n_actions = ensure_int(n_actions, "n_actions", minimum=1)
        self.alpha = ensure_probability(alpha, "alpha")
        self.gamma = ensure_gamma(gamma)
        self.epsilon = ensure_probability(epsilon, "epsilon")
        self.initial_value = float(initial_value)
        self.rng = RNG(seed)
        self.q: Dict[object, List[float]] = {}
        self.updates = 0

    # -- value access -------------------------------------------------
    def q_values(self, state) -> List[float]:
        if state not in self.q:
            self.q[state] = [self.initial_value] * self.n_actions
        return self.q[state]

    def value(self, state) -> float:
        return max(self.q_values(state))

    def greedy_action(self, state) -> int:
        return argmax(self.q_values(state))

    def act(self, state, explore: bool = True) -> int:
        if explore and self.rng.bernoulli(self.epsilon):
            return self.rng.randrange(self.n_actions)
        return self.greedy_action(state)

    def policy_table(self) -> Dict[object, int]:
        return {state: argmax(values) for state, values in self.q.items()}

    # -- learning -----------------------------------------------------
    def _target(self, reward, next_state, done, next_action=None) -> float:
        raise NotImplementedError

    def update(self, state, action, reward, next_state, done, next_action=None) -> float:
        if not 0 <= action < self.n_actions:
            raise AgentError(f"action {action} out of range [0, {self.n_actions})")
        values = self.q_values(state)
        target = self._target(reward, next_state, done, next_action)
        td_error = target - values[action]
        values[action] += self.alpha * td_error
        self.updates += 1
        return td_error

    def learn_episode(self, transitions):
        """Apply ``update`` over a recorded episode; returns TD errors."""
        errors = []
        for i, (state, action, reward, next_state, done) in enumerate(transitions):
            next_action = transitions[i + 1][1] if i + 1 < len(transitions) else None
            errors.append(self.update(state, action, reward, next_state, done, next_action))
        return errors

    # -- persistence --------------------------------------------------
    def to_dict(self):
        return {
            "agent": self.name,
            "n_actions": self.n_actions,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "initial_value": self.initial_value,
            "updates": self.updates,
            "q_table": {state_key(s): list(v) for s, v in self.q.items()},
        }

    def load_dict(self, data):
        self.alpha = ensure_probability(data.get("alpha", self.alpha), "alpha")
        self.gamma = ensure_gamma(data.get("gamma", self.gamma))
        self.epsilon = ensure_probability(data.get("epsilon", self.epsilon), "epsilon")
        self.updates = int(data.get("updates", 0))
        self.q = {
            parse_state_key(key): [float(v) for v in values]
            for key, values in data.get("q_table", {}).items()
        }
        return self

    @classmethod
    def from_dict(cls, data):
        agent = cls(
            n_actions=int(data["n_actions"]),
            alpha=float(data.get("alpha", 0.1)),
            gamma=float(data.get("gamma", 0.99)),
            epsilon=float(data.get("epsilon", 0.1)),
        )
        return agent.load_dict(data)

    def __repr__(self):
        return (f"{type(self).__name__}(n_actions={self.n_actions}, alpha={self.alpha}, "
                f"gamma={self.gamma}, epsilon={self.epsilon}, states={len(self.q)})")


class QLearningAgent(TabularAgent):
    """Off-policy TD control: target uses the best next action."""

    name = "q-learning"

    def _target(self, reward, next_state, done, next_action=None):
        if done:
            return float(reward)
        return reward + self.gamma * self.value(next_state)


class SarsaAgent(TabularAgent):
    """On-policy TD control: target uses the action actually taken next."""

    name = "sarsa"

    def _target(self, reward, next_state, done, next_action=None):
        if done:
            return float(reward)
        if next_action is None:
            next_action = self.act(next_state, explore=True)
        return reward + self.gamma * self.q_values(next_state)[next_action]


class ExpectedSarsaAgent(TabularAgent):
    """Target is the expectation under the epsilon-greedy policy."""

    name = "expected-sarsa"

    def _target(self, reward, next_state, done, next_action=None):
        if done:
            return float(reward)
        values = self.q_values(next_state)
        best = argmax(values)
        expected = 0.0
        for i, v in enumerate(values):
            prob = self.epsilon / self.n_actions
            if i == best:
                prob += 1.0 - self.epsilon
            expected += prob * v
        return reward + self.gamma * expected


class DoubleQLearningAgent(TabularAgent):
    """Two tables; each update bootstraps from the other table."""

    name = "double-q-learning"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.q2: Dict[object, List[float]] = {}

    def _values2(self, state):
        if state not in self.q2:
            self.q2[state] = [self.initial_value] * self.n_actions
        return self.q2[state]

    def q_values(self, state):
        first = super().q_values(state)
        second = self._values2(state)
        return [(a + b) / 2.0 for a, b in zip(first, second)]

    def update(self, state, action, reward, next_state, done, next_action=None):
        if not 0 <= action < self.n_actions:
            raise AgentError(f"action {action} out of range")
        if self.rng.bernoulli(0.5):
            table, other = super().q_values(state), self._values2(next_state)
            best_next = argmax(super().q_values(next_state)) if not done else 0
        else:
            table, other = self._values2(state), super().q_values(next_state)
            best_next = argmax(self._values2(next_state)) if not done else 0
        target = float(reward) if done else reward + self.gamma * other[best_next]
        td_error = target - table[action]
        table[action] += self.alpha * td_error
        self.updates += 1
        return td_error


class DynaQAgent(QLearningAgent):
    """Q-learning plus a learned model used for extra planning updates."""

    name = "dyna-q"

    def __init__(self, *args, planning_steps: int = 10, **kwargs):
        super().__init__(*args, **kwargs)
        self.planning_steps = ensure_int(planning_steps, "planning_steps", minimum=0)
        self.model: Dict[tuple, tuple] = {}

    def update(self, state, action, reward, next_state, done, next_action=None):
        td_error = super().update(state, action, reward, next_state, done, next_action)
        self.model[(state, action)] = (reward, next_state, done)
        self.plan()
        return td_error

    def plan(self, steps: int = None):
        steps = self.planning_steps if steps is None else ensure_int(steps, "steps", minimum=0)
        if not self.model:
            return 0
        keys = list(self.model.keys())
        for _ in range(steps):
            state, action = self.rng.choice(keys)
            reward, next_state, done = self.model[(state, action)]
            # Direct Q update without re-entering planning.
            values = self.q_values(state)
            target = float(reward) if done else reward + self.gamma * self.value(next_state)
            values[action] += self.alpha * (target - values[action])
        return steps


class MonteCarloAgent(TabularAgent):
    """Every-visit Monte Carlo control over complete episodes."""

    name = "monte-carlo"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.returns_sum = defaultdict(float)
        self.returns_count = defaultdict(int)

    def _target(self, reward, next_state, done, next_action=None):
        return float(reward)

    def learn_episode(self, transitions):
        discounted, errors = 0.0, []
        for state, action, reward, _next_state, _done in reversed(transitions):
            discounted = reward + self.gamma * discounted
            key = (state, action)
            self.returns_sum[key] += discounted
            self.returns_count[key] += 1
            average = self.returns_sum[key] / self.returns_count[key]
            values = self.q_values(state)
            errors.append(average - values[action])
            values[action] = average
            self.updates += 1
        return list(reversed(errors))


class RandomAgent(TabularAgent):
    """Baseline that never learns; useful for comparison reports."""

    name = "random"

    def act(self, state, explore: bool = True) -> int:
        return self.rng.randrange(self.n_actions)

    def _target(self, reward, next_state, done, next_action=None):
        return float(reward)

    def update(self, state, action, reward, next_state, done, next_action=None):
        self.updates += 1
        return 0.0


AGENTS: Dict[str, type] = {
    "q-learning": QLearningAgent,
    "sarsa": SarsaAgent,
    "expected-sarsa": ExpectedSarsaAgent,
    "double-q-learning": DoubleQLearningAgent,
    "dyna-q": DynaQAgent,
    "monte-carlo": MonteCarloAgent,
    "random": RandomAgent,
}


def make_agent(name: str, n_actions: int, **kwargs) -> TabularAgent:
    try:
        cls = AGENTS[name]
    except KeyError:
        raise AgentError(f"unknown agent {name!r}; available: {sorted(AGENTS)}") from None
    if cls is DynaQAgent:
        planning = kwargs.pop("planning_steps", 10)
        return cls(n_actions, planning_steps=planning, **kwargs)
    kwargs.pop("planning_steps", None)
    return cls(n_actions, **kwargs)


def list_agents() -> List[str]:
    return sorted(AGENTS)
