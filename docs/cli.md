# Command-line interface

Run as `python -m rl_lab <command>` (with `src` on `PYTHONPATH`) or
as `rl-lab <command>` after `pip install .`. With no command, a demo
experiment runs.

| Command | Purpose |
| --- | --- |
| `health` | Version and catalogue sizes as JSON |
| `list-envs` | Environments with descriptions |
| `list-agents` | Agents and bandit solvers |
| `catalogue` | Full catalogue as JSON |
| `train` | Train one agent; prints a Markdown report |
| `bandit` | Run a bandit experiment; prints summary + ASCII curve |
| `compare` | Train several agents and print a ranking table |
| `optimal` | Exact GridWorld optimum via value iteration |
| `demo` | Quick end-to-end showcase |

## Examples

```bash
PYTHONPATH=src python3 -m rl_lab train --env cliff-walking --agent sarsa \
    --episodes 800 --alpha 0.2 --epsilon 0.1 --seed 7 --report cliff.md

PYTHONPATH=src python3 -m rl_lab train --env taxi-lite --agent dyna-q \
    --episodes 600 --json

PYTHONPATH=src python3 -m rl_lab bandit --solver thompson-sampling \
    --steps 2000 --means 0.1,0.4,0.8,0.3

PYTHONPATH=src python3 -m rl_lab compare --env frozen-lake --episodes 500
PYTHONPATH=src python3 -m rl_lab optimal --width 6 --height 6
```

Invalid options exit with status 2 and an `error: ...` message on
stderr; successful commands exit with status 0.
