"""A tiny plugin registry for environments, agents and bandit solvers."""
from __future__ import annotations

from typing import Dict, List

from .errors import RegistryError
from .validation import ensure_name


class Registry:
    """Named factories with duplicate protection and helpful errors."""

    def __init__(self, kind: str):
        self.kind = ensure_name(kind, "kind")
        self._items: Dict[str, object] = {}
        self._descriptions: Dict[str, str] = {}

    def register(self, name: str, factory, description: str = "", overwrite: bool = False):
        key = ensure_name(name).lower()
        if key in self._items and not overwrite:
            raise RegistryError(f"{self.kind} {key!r} is already registered")
        self._items[key] = factory
        self._descriptions[key] = description
        return factory

    def decorator(self, name: str, description: str = ""):
        def wrap(factory):
            self.register(name, factory, description)
            return factory
        return wrap

    def get(self, name: str):
        key = ensure_name(name).lower()
        try:
            return self._items[key]
        except KeyError:
            raise RegistryError(
                f"unknown {self.kind} {name!r}; available: {self.names()}"
            ) from None

    def create(self, name: str, *args, **kwargs):
        return self.get(name)(*args, **kwargs)

    def names(self) -> List[str]:
        return sorted(self._items)

    def describe(self) -> List[Dict]:
        return [
            {"name": name, "kind": self.kind,
             "description": self._descriptions.get(name, "")}
            for name in self.names()
        ]

    def __contains__(self, name):
        return isinstance(name, str) and name.lower() in self._items

    def __len__(self):
        return len(self._items)


def build_default_registries() -> Dict[str, Registry]:
    from .agents import AGENTS
    from .bandits import BANDIT_SOLVERS
    from .envs import ENVIRONMENTS

    env_registry = Registry("environment")
    descriptions = {
        "gridworld": "Rectangular grid with walls, slip and a goal cell.",
        "lineworld": "One-dimensional corridor, left/right actions.",
        "cliff-walking": "Classic cliff walking with a -100 fall penalty.",
        "frozen-lake": "Slippery lake map with holes and a goal.",
        "bandit": "Stateless multi-armed bandit with Gaussian rewards.",
        "taxi-lite": "Pickup and drop-off delivery on a small grid.",
    }
    for name, cls in ENVIRONMENTS.items():
        env_registry.register(name, cls, descriptions.get(name, ""))

    agent_registry = Registry("agent")
    for name, cls in AGENTS.items():
        agent_registry.register(name, cls, f"Tabular agent: {name}.")

    bandit_registry = Registry("bandit-solver")
    for name, cls in BANDIT_SOLVERS.items():
        bandit_registry.register(name, cls, f"Bandit solver: {name}.")

    return {
        "environments": env_registry,
        "agents": agent_registry,
        "bandit_solvers": bandit_registry,
    }
