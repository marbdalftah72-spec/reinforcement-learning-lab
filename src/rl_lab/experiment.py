"""Experiment configuration, validation and end-to-end running."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from .agents import list_agents, make_agent
from .bandits import list_bandit_solvers, make_bandit_solver
from .envs import MultiArmedBandit, list_envs, make_env
from .errors import ValidationError
from .evaluation import evaluate_agent
from .schedules import epsilon_schedule
from .training import Trainer
from .validation import (
    ensure_choice, ensure_gamma, ensure_int, ensure_name, ensure_probability,
    ensure_seed,
)


@dataclass
class ExperimentConfig:
    """Everything needed to reproduce one training run."""

    name: str = "experiment"
    environment: str = "gridworld"
    agent: str = "q-learning"
    episodes: int = 500
    evaluation_episodes: int = 50
    alpha: float = 0.1
    gamma: float = 0.99
    epsilon: float = 0.2
    epsilon_schedule: str = "exponential"
    epsilon_end: float = 0.01
    planning_steps: int = 10
    seed: Optional[int] = 42
    env_options: Dict = field(default_factory=dict)

    def validate(self) -> "ExperimentConfig":
        self.name = ensure_name(self.name)
        ensure_choice(self.environment, list_envs(), "environment")
        ensure_choice(self.agent, list_agents(), "agent")
        self.episodes = ensure_int(self.episodes, "episodes", minimum=1, maximum=1000000)
        self.evaluation_episodes = ensure_int(
            self.evaluation_episodes, "evaluation_episodes", minimum=1, maximum=100000)
        self.alpha = ensure_probability(self.alpha, "alpha")
        self.gamma = ensure_gamma(self.gamma)
        self.epsilon = ensure_probability(self.epsilon, "epsilon")
        self.epsilon_end = ensure_probability(self.epsilon_end, "epsilon_end")
        ensure_choice(self.epsilon_schedule,
                      ["constant", "linear", "exponential", "step", "inverse"],
                      "epsilon_schedule")
        self.planning_steps = ensure_int(self.planning_steps, "planning_steps", minimum=0)
        self.seed = ensure_seed(self.seed)
        if not isinstance(self.env_options, dict):
            raise ValidationError("env_options must be a dict")
        if self.environment == "bandit":
            raise ValidationError(
                "use BanditExperimentConfig for the bandit environment")
        return self

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "ExperimentConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = set(data) - known
        if unknown:
            raise ValidationError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data).validate()


@dataclass
class BanditExperimentConfig:
    name: str = "bandit-experiment"
    solver: str = "ucb"
    means: List[float] = field(default_factory=lambda: [0.2, 0.5, 0.9, 0.4])
    std: float = 1.0
    steps: int = 1000
    epsilon: float = 0.1
    seed: Optional[int] = 42

    def validate(self) -> "BanditExperimentConfig":
        self.name = ensure_name(self.name)
        ensure_choice(self.solver, list_bandit_solvers(), "solver")
        if not self.means:
            raise ValidationError("means must not be empty")
        self.means = [float(m) for m in self.means]
        if self.std < 0:
            raise ValidationError("std must be >= 0")
        self.steps = ensure_int(self.steps, "steps", minimum=1)
        self.epsilon = ensure_probability(self.epsilon, "epsilon")
        self.seed = ensure_seed(self.seed)
        return self

    def to_dict(self) -> Dict:
        return asdict(self)


class ExperimentRunner:
    """Validate a config, train, evaluate and package the result."""

    def run(self, config: ExperimentConfig) -> Dict:
        config = config.validate() if isinstance(config, ExperimentConfig) \
            else ExperimentConfig.from_dict(config)
        env = make_env(config.environment, seed=config.seed, **config.env_options)
        agent = make_agent(
            config.agent,
            n_actions=env.action_space.n,
            alpha=config.alpha,
            gamma=config.gamma,
            epsilon=config.epsilon,
            seed=(config.seed + 1) if config.seed is not None else None,
            planning_steps=config.planning_steps,
        )
        schedule = epsilon_schedule(
            config.epsilon_schedule, start=config.epsilon,
            end=config.epsilon_end, steps=config.episodes,
        )
        trainer = Trainer(env, agent, epsilon_schedule=schedule)
        history = trainer.train(config.episodes, seed=config.seed)
        evaluation = evaluate_agent(
            lambda: make_env(config.environment, **config.env_options),
            agent,
            episodes=config.evaluation_episodes,
            seed=(config.seed + 1000) if config.seed is not None else None,
        )
        return {
            "name": config.name,
            "config": config.to_dict(),
            "summary": history.summary(),
            "evaluation": {k: v for k, v in evaluation.items() if k != "rewards"},
            "rewards": history.rewards,
            "agent_state": agent.to_dict(),
        }

    def run_bandit(self, config: BanditExperimentConfig) -> Dict:
        config = config.validate() if isinstance(config, BanditExperimentConfig) \
            else BanditExperimentConfig(**config).validate()
        bandit = MultiArmedBandit(means=config.means, std=config.std,
                                  max_steps=config.steps, seed=config.seed)
        solver = make_bandit_solver(
            config.solver, n_arms=len(config.means),
            epsilon=config.epsilon,
            seed=(config.seed + 1) if config.seed is not None else None,
        )
        result = solver.run(bandit, config.steps)
        rewards = result.pop("rewards")
        return {
            "name": config.name,
            "config": config.to_dict(),
            "summary": {
                "mean_reward": result["average_reward"],
                "total_reward": result["total_reward"],
                "cumulative_regret": result["cumulative_regret"],
                "optimal_fraction": result["optimal_fraction"],
                "best_arm": bandit.best_arm,
                "best_arm_estimate": result["best_arm_estimate"],
                "counts": result["counts"],
                "values": result["values"],
            },
            "rewards": rewards,
        }

    def sweep(self, base: ExperimentConfig, agents: List[str]) -> List[Dict]:
        """Run the same config with several agents, best evaluation first."""
        results = []
        for agent_name in agents:
            config = ExperimentConfig.from_dict({**base.to_dict(), "agent": agent_name,
                                                 "name": f"{base.name}-{agent_name}"})
            results.append(self.run(config))
        results.sort(key=lambda r: r["evaluation"]["mean_reward"], reverse=True)
        return results
