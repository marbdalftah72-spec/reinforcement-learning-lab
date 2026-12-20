"""JSON persistence for agents, histories and whole experiments."""
from __future__ import annotations

import json
import os
import re
import time
from typing import Dict, List

from .agents import AGENTS
from .errors import PersistenceError
from .validation import ensure_name


def _ensure_parent(path: str):
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)


def save_json(data, path: str) -> str:
    _ensure_parent(path)
    try:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
    except (OSError, TypeError, ValueError) as exc:
        raise PersistenceError(f"could not save JSON to {path}: {exc}") from exc
    return path


def load_json(path: str):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise PersistenceError(f"file not found: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise PersistenceError(f"could not load JSON from {path}: {exc}") from exc


def save_agent(agent, path: str) -> str:
    return save_json(agent.to_dict(), path)


def load_agent(path: str):
    data = load_json(path)
    name = data.get("agent")
    cls = AGENTS.get(name)
    if cls is None:
        raise PersistenceError(f"unknown agent type in {path}: {name!r}")
    return cls.from_dict(data)


def save_history(history, path: str) -> str:
    data = history.to_dict() if hasattr(history, "to_dict") else history
    return save_json(data, path)


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", ensure_name(text).lower()).strip("-")
    return slug or "experiment"


class ExperimentStore:
    """A directory of experiment result files with an index."""

    def __init__(self, directory: str):
        self.directory = directory
        os.makedirs(self.directory, exist_ok=True)

    def _path(self, name: str) -> str:
        return os.path.join(self.directory, f"{slugify(name)}.json")

    def save(self, name: str, result: Dict) -> str:
        payload = dict(result)
        payload.setdefault("name", name)
        payload.setdefault("saved_at", int(time.time()))
        return save_json(payload, self._path(name))

    def load(self, name: str) -> Dict:
        return load_json(self._path(name))

    def exists(self, name: str) -> bool:
        return os.path.isfile(self._path(name))

    def list_experiments(self) -> List[str]:
        if not os.path.isdir(self.directory):
            return []
        return sorted(
            filename[:-5]
            for filename in os.listdir(self.directory)
            if filename.endswith(".json")
        )

    def delete(self, name: str) -> bool:
        path = self._path(name)
        if os.path.isfile(path):
            os.remove(path)
            return True
        return False

    def index(self) -> List[Dict]:
        rows = []
        for name in self.list_experiments():
            try:
                data = self.load(name)
            except PersistenceError:
                continue
            summary = data.get("summary", {})
            rows.append({
                "name": data.get("name", name),
                "environment": data.get("config", {}).get("environment"),
                "agent": data.get("config", {}).get("agent"),
                "mean_reward": summary.get("mean_reward"),
                "success_rate": summary.get("success_rate"),
                "saved_at": data.get("saved_at"),
            })
        return rows
