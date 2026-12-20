"""Reinforcement Learning Lab.

A dependency-free laboratory for tabular reinforcement learning:
six environments, seven agents, five bandit solvers, training and
evaluation loops, an exact value-iteration oracle, JSON persistence,
Markdown/CSV/HTML reporting, a registry, an API facade and a CLI.

Quick start::

    from rl_lab import LabAPI
    api = LabAPI()
    result = api.run_experiment(environment="gridworld", agent="q-learning",
                                episodes=500, seed=42)
    print(result["evaluation"]["mean_reward"])
"""
from .agents import (
    AGENTS, DynaQAgent, ExpectedSarsaAgent, MonteCarloAgent, QLearningAgent,
    RandomAgent, SarsaAgent, TabularAgent, list_agents, make_agent,
)
from .api import LabAPI, __version__
from .bandits import (
    BANDIT_SOLVERS, EpsilonGreedyBandit, GradientBandit, SoftmaxBandit,
    ThompsonSamplingBandit, UCBBandit, list_bandit_solvers, make_bandit_solver,
)
from .envs import (
    ENVIRONMENTS, CliffWalking, Env, FrozenLakeLite, GridWorld, LineWorld,
    MultiArmedBandit, TaxiLite, list_envs, make_env,
)
from .errors import (
    AgentError, EnvironmentError, PersistenceError, RegistryError, RLLabError,
    ValidationError,
)
from .evaluation import compare_agents, evaluate_agent, value_iteration_gridworld
from .experiment import BanditExperimentConfig, ExperimentConfig, ExperimentRunner
from .metrics import EpisodeResult, RunningMean, TrainingHistory
from .persistence import ExperimentStore, load_agent, load_json, save_agent, save_json
from .policies import EpsilonGreedyPolicy, GreedyPolicy, SoftmaxPolicy
from .registry import Registry, build_default_registries
from .replay import ReplayBuffer, Transition
from .reporting import ascii_curve, csv_report, html_report, markdown_report
from .rng import RNG
from .schedules import (
    ConstantSchedule, ExponentialDecaySchedule, LinearDecaySchedule, epsilon_schedule,
)
from .spaces import Box, Discrete, MultiDiscrete
from .training import EarlyStopping, Trainer, train_agent

__all__ = [
    "__version__", "LabAPI",
    "AGENTS", "TabularAgent", "QLearningAgent", "SarsaAgent", "ExpectedSarsaAgent",
    "DynaQAgent", "MonteCarloAgent", "RandomAgent", "make_agent", "list_agents",
    "BANDIT_SOLVERS", "EpsilonGreedyBandit", "UCBBandit", "ThompsonSamplingBandit",
    "SoftmaxBandit", "GradientBandit", "make_bandit_solver", "list_bandit_solvers",
    "ENVIRONMENTS", "Env", "GridWorld", "LineWorld", "CliffWalking",
    "FrozenLakeLite", "MultiArmedBandit", "TaxiLite", "make_env", "list_envs",
    "RLLabError", "ValidationError", "EnvironmentError", "AgentError",
    "RegistryError", "PersistenceError",
    "evaluate_agent", "compare_agents", "value_iteration_gridworld",
    "ExperimentConfig", "BanditExperimentConfig", "ExperimentRunner",
    "EpisodeResult", "RunningMean", "TrainingHistory",
    "ExperimentStore", "save_json", "load_json", "save_agent", "load_agent",
    "GreedyPolicy", "EpsilonGreedyPolicy", "SoftmaxPolicy",
    "Registry", "build_default_registries",
    "ReplayBuffer", "Transition",
    "markdown_report", "csv_report", "html_report", "ascii_curve",
    "RNG", "ConstantSchedule", "LinearDecaySchedule", "ExponentialDecaySchedule",
    "epsilon_schedule", "Discrete", "Box", "MultiDiscrete",
    "Trainer", "train_agent", "EarlyStopping",
]
