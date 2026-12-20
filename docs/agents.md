# Agents and bandit solvers

## Tabular agents

Every agent takes `n_actions`, `alpha`, `gamma`, `epsilon`, `seed`
and `initial_value`, and implements `act`, `update`, `q_values`,
`greedy_action`, `value`, `policy_table`, `to_dict` / `from_dict`.

| Name | Idea |
| --- | --- |
| `q-learning` | Off-policy TD; target uses the best next action |
| `sarsa` | On-policy TD; target uses the next action actually taken |
| `expected-sarsa` | Target is the expectation under epsilon-greedy |
| `double-q-learning` | Two tables to reduce maximisation bias |
| `dyna-q` | Q-learning plus a learned model and planning updates (`planning_steps`) |
| `monte-carlo` | Every-visit Monte Carlo control over whole episodes |
| `random` | Uniform baseline that never learns |

```python
from rl_lab import make_agent, GridWorld, Trainer

agent = make_agent("dyna-q", n_actions=4, alpha=0.1, epsilon=0.2,
                   planning_steps=20, seed=3)
history = Trainer(GridWorld(), agent).train(300, seed=3)
```

## Bandit solvers

| Name | Idea |
| --- | --- |
| `epsilon-greedy` | Explore uniformly with probability epsilon |
| `ucb` | Upper confidence bound, tunable `c` |
| `thompson-sampling` | Gaussian posterior sampling per arm |
| `softmax` | Boltzmann exploration over estimated values |
| `gradient` | Preference gradient with a reward baseline |

```python
from rl_lab import MultiArmedBandit, make_bandit_solver

bandit = MultiArmedBandit(means=[0.2, 0.5, 0.9], seed=1)
solver = make_bandit_solver("ucb", n_arms=3, seed=1)
print(solver.run(bandit, steps=1000)["cumulative_regret"])
```

## Policies and schedules

Policies (`GreedyPolicy`, `EpsilonGreedyPolicy`, `SoftmaxPolicy`,
`RandomPolicy`) map a value vector to action probabilities.
Schedules (`ConstantSchedule`, `LinearDecaySchedule`,
`ExponentialDecaySchedule`, `StepDecaySchedule`,
`InverseTimeSchedule`, and the `epsilon_schedule` factory) map an
episode index to an exploration rate or learning rate.
