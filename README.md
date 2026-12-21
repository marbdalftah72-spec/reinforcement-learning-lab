# Reinforcement Learning Lab

A runnable **dependency-free** (Python standard library only)
laboratory for tabular reinforcement learning. It is built like a small
platform rather than a single script: environments, agents, bandit
solvers, policies, schedules, replay, training, evaluation, an exact
dynamic-programming oracle, validation, persistence, reporting, a
plugin registry, an API-like facade and a command-line interface —
each in its own module, each covered by tests.

## Highlights

- **6 environments** — GridWorld (walls, slip), LineWorld,
  CliffWalking, FrozenLakeLite, MultiArmedBandit, TaxiLite
  (pickup / drop-off delivery).
- **7 tabular agents** — Q-learning, SARSA, Expected SARSA,
  Double Q-learning, Dyna-Q (model-based planning), Monte Carlo
  control, and a random baseline.
- **5 bandit solvers** — epsilon-greedy, UCB, Gaussian Thompson
  sampling, softmax, and gradient bandit with a reward baseline.
- **Training subsystem** — episode loop, epsilon schedules
  (constant / linear / exponential / step / inverse-time), experience
  replay (uniform and prioritised), callbacks and early stopping.
- **Evaluation subsystem** — greedy rollouts, multi-agent comparison
  tables, and exact value iteration for GridWorld as a ground-truth
  oracle, including policy-agreement scoring.
- **Experiments** — validated dataclass configs, an experiment
  runner, bandit experiments, and multi-agent sweeps; every run is
  seed-reproducible.
- **Persistence** — JSON save/load for agents (full Q-tables),
  histories and whole experiments, plus a directory-backed
  experiment store with an index.
- **Reporting** — Markdown, CSV and HTML reports and ASCII learning
  curves, so results are readable anywhere without plotting libraries.
- **Interfaces** — a `LabAPI` facade returning plain dictionaries and
  a CLI (`python -m rl_lab ...`).

## Quick start

No installation is required; add `src` to `PYTHONPATH`:

```bash
cd project25-reinforcement-learning-lab
PYTHONPATH=src python3 -m rl_lab demo
PYTHONPATH=src python3 -m rl_lab list-envs
PYTHONPATH=src python3 -m rl_lab train --env cliff-walking --agent sarsa --episodes 800
PYTHONPATH=src python3 -m rl_lab bandit --solver ucb --steps 1000
PYTHONPATH=src python3 -m rl_lab compare --env gridworld --episodes 300
PYTHONPATH=src python3 -m rl_lab optimal --width 5 --height 5
```

Or install it (still zero runtime dependencies):

```bash
pip install .
rl-lab demo
```

## Python API

```python
from rl_lab import LabAPI

api = LabAPI(store_directory="results")
print(api.health())
# {'status': 'ok', 'version': '1.0.0', 'environments': 6, ...}

result = api.run_experiment(
    name="gridworld-q",
    environment="gridworld",
    agent="q-learning",
    episodes=500,
    alpha=0.1, gamma=0.99, epsilon=0.2,
    epsilon_schedule="exponential",
    seed=42,
)
print(result["summary"]["last_window_mean"])
print(result["evaluation"]["mean_reward"], result["evaluation"]["success_rate"])

api.save_experiment(result)
print(api.report(result))          # Markdown report as text
print(api.compare()["table"])      # ranked agent comparison
print(api.run_bandit(solver="thompson-sampling", steps=1000)["summary"])
print(api.optimal_gridworld())     # exact optimum via value iteration
```

Lower-level pieces compose freely:

```python
from rl_lab import GridWorld, QLearningAgent, Trainer, epsilon_schedule

env = GridWorld(width=6, height=6, walls=[(2, 2), (2, 3)], slip=0.1)
agent = QLearningAgent(n_actions=4, alpha=0.2, epsilon=0.3, seed=7)
trainer = Trainer(env, agent, epsilon_schedule=epsilon_schedule("linear", 0.3, 0.01, 400))
history = trainer.train(400, seed=7)
print(history.summary())
print(trainer.evaluate(50))
print(env.render())
```

## Project layout

```text
project25-reinforcement-learning-lab/
├── README.md
├── LICENSE                  MIT, full text
├── pyproject.toml
├── docs/                    overview, environments, agents, API, CLI, experiments
├── examples/                runnable example scripts
├── src/rl_lab/              the package (22 modules)
│   ├── errors.py            typed error hierarchy
│   ├── validation.py        shared config validators
│   ├── utils.py             argmax, softmax, returns, state keys
│   ├── rng.py               seeded, reproducible randomness
│   ├── spaces.py            Discrete, Box, MultiDiscrete
│   ├── envs.py              6 environments + factory
│   ├── policies.py          greedy / epsilon-greedy / softmax / random
│   ├── schedules.py         decay schedules for epsilon and alpha
│   ├── replay.py            experience replay buffer
│   ├── agents.py            7 tabular agents + factory
│   ├── bandits.py           5 bandit solvers + factory
│   ├── metrics.py           episode results, running stats, summaries
│   ├── training.py          trainer, callbacks, early stopping
│   ├── evaluation.py        greedy evaluation, comparison, value iteration
│   ├── persistence.py       JSON persistence + experiment store
│   ├── reporting.py         Markdown / CSV / HTML / ASCII curves
│   ├── registry.py          plugin registry for envs, agents, solvers
│   ├── experiment.py        validated configs + experiment runner
│   ├── api.py               LabAPI facade
│   ├── cli.py               command-line interface
│   ├── __init__.py          public exports
│   └── __main__.py          python -m rl_lab
└── tests/                   unittest suite (50+ tests)
```

## Running the tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

The suite covers validation, spaces, every environment, every agent,
bandit solvers, policies, schedules, replay, metrics, training,
evaluation (including the value-iteration oracle), persistence,
reporting, the registry, the experiment runner, the API facade and
the CLI.

## Design notes

- **Reproducibility first.** Every subsystem takes an explicit seed;
  the same config and seed produce identical rewards on any machine.
- **One agent interface.** `act` / `update` / `q_values` /
  `to_dict` lets the trainer, evaluator, runner and API treat all
  agents interchangeably, including Monte Carlo (episode-based) and
  Dyna-Q (planning-based).
- **Validation at the boundary.** Configs, actions, probabilities,
  coordinates and registry names are checked with typed errors
  (`ValidationError`, `EnvironmentError`, `AgentError`, ...).
- **An oracle for honesty.** Value iteration gives the exact optimal
  GridWorld value and policy, so learned policies can be scored
  against ground truth instead of vibes.
- **Plain data out.** Results are JSON-friendly dictionaries; reports
  render to Markdown, CSV, HTML or ASCII with no extra tooling.

## Documentation

See [`docs/`](docs/): [overview](docs/overview.md),
[environments](docs/environments.md), [agents](docs/agents.md),
[API](docs/api.md), [CLI](docs/cli.md) and
[experiments](docs/experiments.md).

## License

MIT — see [LICENSE](LICENSE).


---

## 🖼️ Project Snapshot

![Reinforcement Learning Lab cover](https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:203a43,100:2c5364&height=160&section=header&text=Reinforcement%20Learning%20Lab&fontSize=38&fontColor=ffffff&animation=fadeIn)

![Reinforcement Learning Lab repository card](https://github-readme-stats.vercel.app/api/pin/?username=marbdalftah72-spec&repo=reinforcement-learning-lab&theme=tokyonight&hide_border=true)

[🌐 Portfolio](https://marbdalftah72-spec.github.io/portfolio/) · [💼 LinkedIn](https://www.linkedin.com/in/ammar-abdelfttah-4279b0325/) · [🐙 GitHub Profile](https://github.com/marbdalftah72-spec)
