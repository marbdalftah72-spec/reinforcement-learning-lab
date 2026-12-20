# API reference

`LabAPI` is the stable, dictionary-in / dictionary-out facade.
Construct it with an optional store directory for persistence:

```python
from rl_lab import LabAPI
api = LabAPI(store_directory="results")
```

## Discovery

- `health()` → status, version, catalogue sizes.
- `list_environments()`, `list_agents()`, `list_bandit_solvers()`
  → lists of `{name, kind, description}`.
- `catalogue()` → all three lists in one dict.

## Construction

- `create_environment(name="gridworld", **options)` → environment.
- `create_agent(name="q-learning", n_actions=4, **options)` → agent.

## Experiments

- `run_experiment(config=None, **overrides)` → result dict with
  `config`, training `summary`, greedy `evaluation`, per-episode
  `rewards` and the serialised `agent_state`.
- `run_bandit(config=None, **overrides)` → bandit result with regret,
  optimal-pull fraction and arm statistics.
- `compare(environment, agents, episodes, evaluation_episodes, seed)`
  → ranked rows plus a Markdown table.
- `optimal_gridworld(**options)` → exact value-iteration optimum.
- `demo(episodes, seed)` → one-call showcase with report and curve.

## Persistence and reporting

- `save_experiment(result, name=None)` / `load_experiment(name)` /
  `list_saved_experiments()` — backed by the experiment store.
- `save_agent(agent, path)` / `load_agent(path)` — full Q-table JSON.
- `report(result, path=None, fmt="markdown")` — returns report text,
  or writes it (`markdown` / `html` / `csv`) and returns the path.

Invalid names, probabilities, episode counts and similar inputs
raise typed errors from `rl_lab.errors` (`ValidationError`,
`EnvironmentError`, `AgentError`, `RegistryError`,
`PersistenceError`), all subclasses of `RLLabError`.
