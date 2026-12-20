# Experiments, persistence and reporting

## Configuration

`ExperimentConfig` is a validated dataclass; unknown keys, unknown
environment/agent names, out-of-range probabilities and non-positive
episode counts all raise `ValidationError` before any training runs.

```python
from rl_lab import ExperimentConfig, ExperimentRunner

config = ExperimentConfig(
    name="cliff-sarsa", environment="cliff-walking", agent="sarsa",
    episodes=800, alpha=0.2, epsilon=0.1,
    epsilon_schedule="linear", epsilon_end=0.01, seed=7,
)
result = ExperimentRunner().run(config)
```

`ExperimentRunner.sweep(base_config, agents)` runs one config across
several agents and returns results sorted by evaluation reward.
`BanditExperimentConfig` + `run_bandit` cover bandit studies.

## Reproducibility

The seed drives the environment, the agent and evaluation (derived
seeds), so a stored config fully reproduces a run. Results contain
the config, training summary, greedy evaluation, every episode
reward and the final agent state.

## Persistence

```python
from rl_lab import ExperimentStore, save_agent, load_agent

store = ExperimentStore("results")
store.save("cliff-sarsa", result)
print(store.list_experiments())
print(store.index())          # name, env, agent, mean reward, ...
loaded = store.load("cliff-sarsa")

save_agent(agent, "results/agent.json")
agent2 = load_agent("results/agent.json")   # Q-table restored
```

## Reporting

`markdown_report(result)`, `html_report(result)`,
`csv_report([result_a, result_b])`, `comparison_table(rows)` and
`ascii_curve(rewards)` render results without any plotting library.
`write_report(result, path, fmt)` writes Markdown, HTML or CSV.
