# Environments

All environments share `reset(seed=None)` and
`step(action) -> (next_state, reward, done, info)`. Grid-like
environments use actions `0=up, 1=right, 2=down, 3=left`.
Stepping after `done` or with an out-of-range action raises
`EnvironmentError`. Episodes truncate at `max_steps`; `info` then
contains `"truncated": True`.

## gridworld

`GridWorld(width=5, height=5, start=(0,0), goal=None, walls=(),
step_reward=-0.1, goal_reward=10.0, wall_reward=-1.0, slip=0.0)`

Reach the goal cell. Bumping a wall or the border keeps the agent in
place and pays `wall_reward`. With `slip > 0` a random other action
is executed instead, with that probability. `render()` draws an
ASCII map (`A` agent, `G` goal, `#` wall, `S` start).

## lineworld

`LineWorld(length=7, start=0, goal=None)` — one-dimensional corridor,
action `0` moves left, `1` moves right. A minimal sanity environment.

## cliff-walking

`CliffWalking(width=12, height=4)` — the classic Sutton & Barto task.
The bottom row between start and goal is a cliff: falling costs
-100 and returns the agent to the start. Every other step costs -1.
SARSA and Q-learning famously learn different routes here.

## frozen-lake

`FrozenLakeLite(layout=None, slip=0.2)` — slippery grid from a text
map (`S` start, `F` frozen, `H` hole, `G` goal). Reward is 1.0 at
the goal and 0.0 elsewhere; holes end the episode. Slip turns the
action sideways.

## bandit

`MultiArmedBandit(means=(0.2, 0.5, 0.9, 0.4), std=1.0)` — stateless;
each arm pays a Gaussian reward. `info` reports per-step `regret`
and whether the pull was `optimal`. Drive it with the solvers in
`bandits.py` or `LabAPI.run_bandit`.

## taxi-lite

`TaxiLite(width=4, height=4, passenger=(0,3), depot=(3,0))` — state
is `(x, y, carrying)`. Actions 0-3 move, action 4 interacts:
pickup at the passenger (+1), drop-off at the depot (+10, done),
anything else is an invalid interaction (-1).
