# Overview

The Reinforcement Learning Lab is a dependency-free Python platform
for tabular reinforcement learning. It is organised as cooperating
subsystems, each in its own module under `src/rl_lab/`:

| Subsystem | Module | Responsibility |
| --- | --- | --- |
| Errors | `errors.py` | Typed exception hierarchy |
| Validation | `validation.py` | Config and argument checking |
| Utilities | `utils.py` | argmax, softmax, discounted returns, state keys |
| Randomness | `rng.py` | Seeded, reproducible RNG wrapper |
| Spaces | `spaces.py` | Discrete, Box, MultiDiscrete |
| Environments | `envs.py` | Six environments behind one contract |
| Policies | `policies.py` | Action selection over value vectors |
| Schedules | `schedules.py` | Epsilon / learning-rate decay |
| Replay | `replay.py` | Experience replay buffer |
| Agents | `agents.py` | Seven tabular agents |
| Bandits | `bandits.py` | Five bandit solvers |
| Metrics | `metrics.py` | Episode results and summaries |
| Training | `training.py` | Episode loop, callbacks, early stopping |
| Evaluation | `evaluation.py` | Greedy rollouts, comparison, value iteration |
| Persistence | `persistence.py` | JSON storage and experiment store |
| Reporting | `reporting.py` | Markdown, CSV, HTML, ASCII curves |
| Registry | `registry.py` | Named factories with descriptions |
| Experiments | `experiment.py` | Validated configs and the runner |
| API | `api.py` | `LabAPI` facade returning plain dicts |
| CLI | `cli.py` | `python -m rl_lab <command>` |

## Core contracts

- Environment: `reset(seed=None) -> state` and
  `step(action) -> (next_state, reward, done, info)`.
- Agent: `act(state, explore)`, `update(state, action, reward,
  next_state, done, next_action)`, `q_values(state)`, `to_dict()`.
- Everything stochastic accepts a seed; identical seed + config
  reproduces identical results.

## Typical flow

1. Build or look up an environment and an agent (directly, through
   factories, or through the registry).
2. Train with `Trainer` or `ExperimentRunner`, optionally with an
   epsilon schedule and replay buffer.
3. Evaluate greedily, compare agents, and score against the exact
   value-iteration optimum for GridWorld.
4. Persist the result in the experiment store and render a report.
