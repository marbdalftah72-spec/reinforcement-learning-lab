"""Quickstart: train, evaluate, compare and report — stdlib only.

Run from the project root:
    PYTHONPATH=src python3 examples/quickstart.py
"""
from rl_lab import LabAPI


def main():
    api = LabAPI()
    print("health:", api.health())

    result = api.run_experiment(
        name="quickstart-gridworld",
        environment="gridworld",
        agent="q-learning",
        episodes=400,
        seed=42,
    )
    print("training last-window mean:", round(result["summary"]["last_window_mean"], 3))
    print("evaluation mean reward:  ", round(result["evaluation"]["mean_reward"], 3))
    print("evaluation success rate: ", round(result["evaluation"]["success_rate"], 3))
    print("exact optimum (value iteration):", api.optimal_gridworld())

    print()
    print(api.compare(episodes=250)["table"])
    print()
    print("bandit:", api.run_bandit(solver="ucb", steps=800)["summary"])


if __name__ == "__main__":
    main()
