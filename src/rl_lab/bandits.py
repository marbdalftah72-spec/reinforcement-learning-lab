"""Multi-armed bandit solvers: epsilon-greedy, UCB, Thompson, softmax."""
from __future__ import annotations

import math
from typing import Dict, List

from .errors import AgentError
from .rng import RNG
from .utils import argmax, softmax
from .validation import ensure_int, ensure_positive, ensure_probability


class BanditSolver:
    name = "bandit-solver"

    def __init__(self, n_arms: int, seed=None):
        self.n_arms = ensure_int(n_arms, "n_arms", minimum=1)
        self.rng = RNG(seed)
        self.counts = [0] * self.n_arms
        self.values = [0.0] * self.n_arms
        self.total_reward = 0.0
        self.steps = 0

    def select(self) -> int:
        raise NotImplementedError

    def update(self, arm: int, reward: float):
        if not 0 <= arm < self.n_arms:
            raise AgentError(f"arm {arm} out of range [0, {self.n_arms})")
        self.counts[arm] += 1
        self.steps += 1
        self.total_reward += float(reward)
        # Incremental mean keeps estimates exact without storing history.
        self.values[arm] += (float(reward) - self.values[arm]) / self.counts[arm]

    def best_arm_estimate(self) -> int:
        return argmax(self.values)

    def summary(self) -> Dict:
        return {
            "solver": self.name,
            "steps": self.steps,
            "total_reward": self.total_reward,
            "average_reward": self.total_reward / self.steps if self.steps else 0.0,
            "counts": list(self.counts),
            "values": list(self.values),
            "best_arm_estimate": self.best_arm_estimate(),
        }

    def run(self, bandit, steps: int) -> Dict:
        """Pull arms on a ``MultiArmedBandit`` for ``steps`` rounds."""
        ensure_int(steps, "steps", minimum=1)
        bandit.reset()
        rewards, optimal, regret = [], 0, 0.0
        for _ in range(steps):
            arm = self.select()
            _state, reward, _done, info = bandit.step(arm)
            self.update(arm, reward)
            rewards.append(reward)
            regret += info["regret"]
            optimal += 1 if info["optimal"] else 0
            if _done:
                bandit.reset()
        result = self.summary()
        result.update({
            "cumulative_regret": regret,
            "optimal_fraction": optimal / steps,
            "rewards": rewards,
        })
        return result


class EpsilonGreedyBandit(BanditSolver):
    name = "epsilon-greedy"

    def __init__(self, n_arms, epsilon: float = 0.1, seed=None):
        super().__init__(n_arms, seed=seed)
        self.epsilon = ensure_probability(epsilon, "epsilon")

    def select(self):
        if self.rng.bernoulli(self.epsilon):
            return self.rng.randrange(self.n_arms)
        return argmax(self.values)


class UCBBandit(BanditSolver):
    """Upper-confidence-bound exploration with tunable confidence ``c``."""

    name = "ucb"

    def __init__(self, n_arms, c: float = 2.0, seed=None):
        super().__init__(n_arms, seed=seed)
        self.c = ensure_positive(c, "c")

    def upper_bounds(self) -> List[float]:
        bounds = []
        for arm in range(self.n_arms):
            if self.counts[arm] == 0:
                bounds.append(float("inf"))
            else:
                bonus = self.c * math.sqrt(math.log(max(self.steps, 1)) / self.counts[arm])
                bounds.append(self.values[arm] + bonus)
        return bounds

    def select(self):
        return argmax(self.upper_bounds())


class ThompsonSamplingBandit(BanditSolver):
    """Gaussian Thompson sampling with a normal posterior per arm."""

    name = "thompson-sampling"

    def __init__(self, n_arms, prior_mean: float = 0.0, prior_std: float = 1.0,
                 reward_std: float = 1.0, seed=None):
        super().__init__(n_arms, seed=seed)
        self.prior_mean = float(prior_mean)
        self.prior_std = ensure_positive(prior_std, "prior_std")
        self.reward_std = ensure_positive(reward_std, "reward_std")
        self._sums = [0.0] * self.n_arms

    def update(self, arm, reward):
        super().update(arm, reward)
        self._sums[arm] += float(reward)

    def posterior(self, arm: int):
        prior_var = self.prior_std ** 2
        reward_var = self.reward_std ** 2
        precision = 1.0 / prior_var + self.counts[arm] / reward_var
        variance = 1.0 / precision
        mean = variance * (self.prior_mean / prior_var + self._sums[arm] / reward_var)
        return mean, math.sqrt(variance)

    def select(self):
        samples = []
        for arm in range(self.n_arms):
            mean, std = self.posterior(arm)
            samples.append(self.rng.gauss(mean, std))
        return argmax(samples)


class SoftmaxBandit(BanditSolver):
    name = "softmax"

    def __init__(self, n_arms, temperature: float = 0.5, seed=None):
        super().__init__(n_arms, seed=seed)
        self.temperature = ensure_positive(temperature, "temperature")

    def probabilities(self) -> List[float]:
        return softmax(self.values, self.temperature)

    def select(self):
        return self.rng.choices(list(range(self.n_arms)), weights=self.probabilities(), k=1)[0]


class GradientBandit(BanditSolver):
    """Gradient bandit with preferences and a reward baseline (Sutton & Barto)."""

    name = "gradient"

    def __init__(self, n_arms, alpha: float = 0.1, seed=None):
        super().__init__(n_arms, seed=seed)
        self.alpha = ensure_positive(alpha, "alpha")
        self.preferences = [0.0] * self.n_arms
        self._average_reward = 0.0

    def probabilities(self) -> List[float]:
        return softmax(self.preferences, 1.0)

    def select(self):
        return self.rng.choices(list(range(self.n_arms)), weights=self.probabilities(), k=1)[0]

    def update(self, arm, reward):
        if not 0 <= arm < self.n_arms:
            raise AgentError(f"arm {arm} out of range")
        probs = self.probabilities()
        self.steps += 1
        self.counts[arm] += 1
        self.total_reward += float(reward)
        self._average_reward += (float(reward) - self._average_reward) / self.steps
        delta = float(reward) - self._average_reward
        for i in range(self.n_arms):
            if i == arm:
                self.preferences[i] += self.alpha * delta * (1.0 - probs[i])
            else:
                self.preferences[i] -= self.alpha * delta * probs[i]
        self.values[arm] += (float(reward) - self.values[arm]) / self.counts[arm]


BANDIT_SOLVERS: Dict[str, type] = {
    "epsilon-greedy": EpsilonGreedyBandit,
    "ucb": UCBBandit,
    "thompson-sampling": ThompsonSamplingBandit,
    "softmax": SoftmaxBandit,
    "gradient": GradientBandit,
}


def make_bandit_solver(name: str, n_arms: int, **kwargs) -> BanditSolver:
    try:
        cls = BANDIT_SOLVERS[name]
    except KeyError:
        raise AgentError(
            f"unknown bandit solver {name!r}; available: {sorted(BANDIT_SOLVERS)}"
        ) from None
    # Drop options a given solver does not accept, so one config can drive all.
    accepted = {
        "epsilon-greedy": {"epsilon", "seed"},
        "ucb": {"c", "seed"},
        "thompson-sampling": {"prior_mean", "prior_std", "reward_std", "seed"},
        "softmax": {"temperature", "seed"},
        "gradient": {"alpha", "seed"},
    }[name]
    return cls(n_arms, **{k: v for k, v in kwargs.items() if k in accepted})


def list_bandit_solvers() -> List[str]:
    return sorted(BANDIT_SOLVERS)
