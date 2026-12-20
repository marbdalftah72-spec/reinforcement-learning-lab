"""SARSA vs Q-learning on CliffWalking — the classic on/off-policy split.

Run from the project root:
    PYTHONPATH=src python3 examples/cliff_walking.py
"""
from rl_lab import ExperimentConfig, ExperimentRunner


def main():
    runner = ExperimentRunner()
    base = ExperimentConfig(
        name="cliff", environment="cliff-walking", episodes=600,
        alpha=0.2, epsilon=0.1, epsilon_schedule="constant", seed=11,
    )
    for result in runner.sweep(base, ["sarsa", "q-learning", "expected-sarsa"]):
        summary, evaluation = result["summary"], result["evaluation"]
        print(
            f"{result['config']['agent']:<16} "
            f"train(last100)={summary['last_window_mean']:8.2f}  "
            f"eval={evaluation['mean_reward']:8.2f}  "
            f"success={evaluation['success_rate']:.2f}"
        )


if __name__ == "__main__":
    main()
