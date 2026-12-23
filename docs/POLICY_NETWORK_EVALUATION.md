# Policy Network Evaluation Guide

How to evaluate a policy-gradient / policy-network implementation so that an
"improved" version can be compared honestly against the original.

## Compare like with like

- Same environment, episode length, reward definition, and discount factor
  for the original and improved networks.
- Same number of training episodes and the same evaluation protocol:
  greedy/mean action at test time, fixed evaluation seeds, no exploration
  noise during measurement.
- Change one factor at a time (architecture, learning rate, baseline,
  entropy coefficient, advantage normalization). A bundle of changes cannot
  be attributed.

## What to record per run

| Field | Example |
| --- | --- |
| Variant name | `orig`, `improved_v2` |
| Seed | 0, 1, 2 |
| Episodes trained | 1000 |
| Mean return (last 100 train episodes) |  |
| Mean return (evaluation, 50 episodes) |  |
| Std across evaluation episodes |  |
| Wall-clock training time |  |

Save raw per-episode rewards as arrays (`.npy`) named by variant and seed;
plots are regenerated from those arrays, never hand-edited.

## Reading reward curves

- Plot a rolling mean (window 20-50 episodes) over the raw curve; report
  both the final rolling mean and the area under the curve (sample
  efficiency).
- High variance across seeds is a result, not noise to hide: show per-seed
  curves or a mean band.
- A variant that reaches the same return in half the episodes is a genuine
  improvement even when final returns tie.
- Watch for collapse: return rising then crashing usually indicates too
  large a learning rate or missing advantage normalization.

## Baselines that must stay in the table

1. Random policy.
2. Original policy network (unchanged).
3. Improved policy network.
4. A simple heuristic for the task, when one exists.

## Artifact hygiene

- Commit source, configuration, and small result arrays/plots.
- Never commit virtual environments, `__pycache__`, model checkpoints larger
  than a few MB, or local absolute paths.
- Pin dependencies in `requirements.txt`; record the framework version used
  for each reported result.
- Keep generated reports (PDF/plots) reproducible from committed data by a
  single documented command.
