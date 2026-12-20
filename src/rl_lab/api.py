"""API-like facade over the whole lab.

``LabAPI`` is the stable surface other programs (and the CLI) use:
discovery, construction, training, bandits, comparison, persistence
and reporting — all returning plain JSON-friendly dictionaries.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

from .agents import list_agents, make_agent
from .bandits import list_bandit_solvers
from .envs import GridWorld, list_envs, make_env
from .evaluation import compare_agents, value_iteration_gridworld
from .experiment import BanditExperimentConfig, ExperimentConfig, ExperimentRunner
from .persistence import ExperimentStore, load_agent, save_agent
from .registry import build_default_registries
from .reporting import ascii_curve, comparison_table, markdown_report, write_report
from .training import Trainer

__version__ = "1.0.0"


class LabAPI:
    def __init__(self, store_directory: Optional[str] = None):
        self.runner = ExperimentRunner()
        self.registries = build_default_registries()
        self.store = ExperimentStore(store_directory) if store_directory else None

    # -- discovery ----------------------------------------------------
    def health(self) -> Dict:
        return {
            "status": "ok",
            "version": __version__,
            "environments": len(list_envs()),
            "agents": len(list_agents()),
            "bandit_solvers": len(list_bandit_solvers()),
        }

    def list_environments(self) -> List[Dict]:
        return self.registries["environments"].describe()

    def list_agents(self) -> List[Dict]:
        return self.registries["agents"].describe()

    def list_bandit_solvers(self) -> List[Dict]:
        return self.registries["bandit_solvers"].describe()

    def catalogue(self) -> Dict:
        return {
            "environments": self.list_environments(),
            "agents": self.list_agents(),
            "bandit_solvers": self.list_bandit_solvers(),
        }

    # -- construction -------------------------------------------------
    def create_environment(self, name: str = "gridworld", **options):
        return make_env(name, **options)

    def create_agent(self, name: str = "q-learning", n_actions: int = 4, **options):
        return make_agent(name, n_actions=n_actions, **options)

    # -- experiments --------------------------------------------------
    def run_experiment(self, config: Optional[Dict] = None, **overrides) -> Dict:
        data = dict(config or {})
        data.update(overrides)
        return self.runner.run(ExperimentConfig.from_dict(data))

    def run_bandit(self, config: Optional[Dict] = None, **overrides) -> Dict:
        data = dict(config or {})
        data.update(overrides)
        return self.runner.run_bandit(BanditExperimentConfig(**data))

    def compare(self, environment: str = "gridworld",
                agents: Optional[List[str]] = None,
                episodes: int = 300, evaluation_episodes: int = 30,
                seed: int = 42) -> Dict:
        names = agents or ["q-learning", "sarsa", "expected-sarsa", "random"]
        trained = {}
        for name in names:
            env = make_env(environment, seed=seed)
            agent = make_agent(name, n_actions=env.action_space.n,
                               epsilon=0.2, seed=seed + 1)
            Trainer(env, agent).train(episodes, seed=seed)
            trained[name] = agent
        rows = compare_agents(lambda: make_env(environment), trained,
                              episodes=evaluation_episodes, seed=seed + 500)
        return {"environment": environment, "rows": rows,
                "table": comparison_table(rows)}

    def optimal_gridworld(self, **options) -> Dict:
        env = GridWorld(**options)
        result = value_iteration_gridworld(env)
        return {
            "start_value": result["start_value"],
            "optimal_first_action": result["optimal_first_action"],
            "iterations": result["iterations"],
            "states": len(result["values"]),
        }

    def demo(self, episodes: int = 400, seed: int = 42) -> Dict:
        """One-call showcase: train Q-learning and summarise it."""
        result = self.run_experiment(
            name="demo-gridworld", environment="gridworld",
            agent="q-learning", episodes=episodes, seed=seed,
        )
        return {
            "name": result["name"],
            "summary": result["summary"],
            "evaluation": result["evaluation"],
            "curve": ascii_curve(result["rewards"]),
            "report": markdown_report(result),
        }

    # -- persistence & reporting --------------------------------------
    def save_experiment(self, result: Dict, name: Optional[str] = None) -> str:
        if self.store is None:
            raise ValueError("LabAPI was created without a store_directory")
        return self.store.save(name or result.get("name", "experiment"), result)

    def load_experiment(self, name: str) -> Dict:
        if self.store is None:
            raise ValueError("LabAPI was created without a store_directory")
        return self.store.load(name)

    def list_saved_experiments(self) -> List[Dict]:
        if self.store is None:
            return []
        return self.store.index()

    def save_agent(self, agent, path: str) -> str:
        return save_agent(agent, path)

    def load_agent(self, path: str):
        return load_agent(path)

    def report(self, result: Dict, path: Optional[str] = None,
               fmt: str = "markdown") -> str:
        if path:
            write_report(result, path, fmt=fmt)
            return os.path.abspath(path)
        return markdown_report(result)
