"""Training loop: episodes, epsilon schedules, replay and callbacks."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

from .agents import MonteCarloAgent
from .metrics import EpisodeResult, TrainingHistory
from .replay import ReplayBuffer
from .schedules import Schedule
from .validation import ensure_int


class Trainer:
    """Run an agent in an environment for a number of episodes.

    Parameters mirror a typical experiment config so the same object can
    be driven from Python, the CLI, the experiment runner or the API.
    """

    def __init__(self, env, agent, epsilon_schedule: Optional[Schedule] = None,
                 replay: Optional[ReplayBuffer] = None,
                 callbacks: Optional[List[Callable]] = None):
        self.env = env
        self.agent = agent
        self.epsilon_schedule = epsilon_schedule
        self.replay = replay
        self.callbacks = list(callbacks or [])
        self.history = TrainingHistory()

    def add_callback(self, callback: Callable):
        self.callbacks.append(callback)
        return self

    def _run_episode(self, episode: int, learn: bool = True) -> EpisodeResult:
        if self.epsilon_schedule is not None and learn:
            self.agent.epsilon = max(0.0, min(1.0, self.epsilon_schedule.value_at(episode)))
        state = self.env.reset()
        action = self.agent.act(state, explore=learn)
        total_reward, length, success = 0.0, 0, False
        td_errors, transitions = [], []
        while True:
            next_state, reward, done, info = self.env.step(action)
            total_reward += reward
            length += 1
            success = bool(info.get("reached_goal") or info.get("delivered") or success)
            next_action = None if done else self.agent.act(next_state, explore=learn)
            transitions.append((state, action, reward, next_state, done))
            if self.replay is not None and learn:
                self.replay.add(state, action, reward, next_state, done)
            if learn and not isinstance(self.agent, MonteCarloAgent):
                td_errors.append(
                    self.agent.update(state, action, reward, next_state, done, next_action)
                )
            if done:
                break
            state, action = next_state, next_action
        if learn and isinstance(self.agent, MonteCarloAgent):
            td_errors = self.agent.learn_episode(transitions)
        result = EpisodeResult(
            episode=episode,
            total_reward=total_reward,
            length=length,
            success=success,
            epsilon=float(getattr(self.agent, "epsilon", 0.0)),
            mean_td_error=(sum(abs(e) for e in td_errors) / len(td_errors)) if td_errors else 0.0,
        )
        return result

    def train(self, episodes: int = 500, seed=None) -> TrainingHistory:
        ensure_int(episodes, "episodes", minimum=1)
        if seed is not None:
            self.env.rng.reseed(seed)
            self.agent.rng.reseed(seed + 1)
        self.history = TrainingHistory()
        for episode in range(episodes):
            result = self._run_episode(episode, learn=True)
            self.history.add(result)
            for callback in self.callbacks:
                callback(episode, result, self)
        return self.history

    def evaluate(self, episodes: int = 50, seed=None) -> Dict:
        """Greedy rollouts with learning switched off."""
        ensure_int(episodes, "episodes", minimum=1)
        if seed is not None:
            self.env.rng.reseed(seed)
        results = [self._run_episode(i, learn=False) for i in range(episodes)]
        from .metrics import summarise_episodes
        summary = summarise_episodes(results, tail=min(50, episodes))
        summary["rewards"] = [r.total_reward for r in results]
        return summary


def train_agent(env, agent, episodes: int = 500, seed=None,
                epsilon_schedule: Optional[Schedule] = None) -> TrainingHistory:
    return Trainer(env, agent, epsilon_schedule=epsilon_schedule).train(episodes, seed=seed)


class EarlyStopping:
    """Callback that flags when the recent mean stops improving."""

    def __init__(self, patience: int = 100, window: int = 20, min_delta: float = 0.0):
        self.patience = ensure_int(patience, "patience", minimum=1)
        self.window = ensure_int(window, "window", minimum=1)
        self.min_delta = float(min_delta)
        self.best = None
        self.best_episode = -1
        self.should_stop = False
        self._rewards: List[float] = []

    def __call__(self, episode, result, trainer):
        self._rewards.append(result.total_reward)
        if len(self._rewards) < self.window:
            return
        recent = sum(self._rewards[-self.window:]) / self.window
        if self.best is None or recent > self.best + self.min_delta:
            self.best, self.best_episode = recent, episode
        elif episode - self.best_episode >= self.patience:
            self.should_stop = True
