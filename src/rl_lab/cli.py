"""Command-line interface: ``python -m rl_lab <command>`` or ``rl-lab``."""
from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .api import LabAPI
from .errors import RLLabError
from .reporting import ascii_curve, markdown_report, write_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rl-lab",
        description="Reinforcement Learning Lab — environments, agents, "
                    "bandits, training, evaluation and reporting.",
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("health", help="Show version and catalogue sizes")
    sub.add_parser("list-envs", help="List environments")
    sub.add_parser("list-agents", help="List agents and bandit solvers")
    sub.add_parser("catalogue", help="Full catalogue as JSON")

    train = sub.add_parser("train", help="Train an agent in an environment")
    train.add_argument("--env", default="gridworld")
    train.add_argument("--agent", default="q-learning")
    train.add_argument("--episodes", type=int, default=500)
    train.add_argument("--alpha", type=float, default=0.1)
    train.add_argument("--gamma", type=float, default=0.99)
    train.add_argument("--epsilon", type=float, default=0.2)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--name", default="cli-experiment")
    train.add_argument("--report", default=None, help="Write a Markdown report here")
    train.add_argument("--json", action="store_true", help="Print JSON instead of text")

    bandit = sub.add_parser("bandit", help="Run a multi-armed bandit experiment")
    bandit.add_argument("--solver", default="ucb")
    bandit.add_argument("--steps", type=int, default=1000)
    bandit.add_argument("--epsilon", type=float, default=0.1)
    bandit.add_argument("--seed", type=int, default=42)
    bandit.add_argument("--means", default="0.2,0.5,0.9,0.4",
                        help="Comma-separated arm means")

    compare = sub.add_parser("compare", help="Train and rank several agents")
    compare.add_argument("--env", default="gridworld")
    compare.add_argument("--episodes", type=int, default=300)
    compare.add_argument("--seed", type=int, default=42)

    demo = sub.add_parser("demo", help="Quick end-to-end showcase")
    demo.add_argument("--episodes", type=int, default=400)
    demo.add_argument("--seed", type=int, default=42)

    optimal = sub.add_parser("optimal", help="Exact value iteration for GridWorld")
    optimal.add_argument("--width", type=int, default=5)
    optimal.add_argument("--height", type=int, default=5)

    return parser


def _print_json(data):
    print(json.dumps(data, indent=2, default=str))


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    api = LabAPI()
    command = args.command or "demo"

    try:
        if command == "health":
            _print_json(api.health())
        elif command == "list-envs":
            for row in api.list_environments():
                print(f"{row['name']:<16} {row['description']}")
        elif command == "list-agents":
            for row in api.list_agents():
                print(f"agent          {row['name']}")
            for row in api.list_bandit_solvers():
                print(f"bandit-solver  {row['name']}")
        elif command == "catalogue":
            _print_json(api.catalogue())
        elif command == "train":
            result = api.run_experiment(
                name=args.name, environment=args.env, agent=args.agent,
                episodes=args.episodes, alpha=args.alpha, gamma=args.gamma,
                epsilon=args.epsilon, seed=args.seed,
            )
            if args.report:
                write_report(result, args.report, fmt="markdown")
                print(f"report written to {args.report}")
            if args.json:
                slim = {k: v for k, v in result.items()
                        if k not in ("rewards", "agent_state")}
                _print_json(slim)
            else:
                print(markdown_report(result))
        elif command == "bandit":
            means = [float(part) for part in args.means.split(",") if part.strip()]
            result = api.run_bandit(
                solver=args.solver, steps=args.steps, epsilon=args.epsilon,
                seed=args.seed, means=means,
            )
            _print_json(result["summary"])
            print(ascii_curve(result["rewards"]))
        elif command == "compare":
            result = api.compare(environment=args.env, episodes=args.episodes,
                                 seed=args.seed)
            print(result["table"])
        elif command == "optimal":
            _print_json(api.optimal_gridworld(width=args.width, height=args.height))
        else:  # demo
            result = api.demo(episodes=getattr(args, "episodes", 400),
                              seed=getattr(args, "seed", 42))
            print(result["report"])
    except (RLLabError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
