import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rl_lab import LabAPI
from rl_lab.cli import main as cli_main
from rl_lab.errors import ValidationError
from rl_lab.experiment import ExperimentConfig, ExperimentRunner


class TestExperiment(unittest.TestCase):
    def test_config_validation(self):
        config = ExperimentConfig().validate()
        self.assertEqual(config.environment, "gridworld")
        with self.assertRaises(ValidationError):
            ExperimentConfig(environment="nope").validate()
        with self.assertRaises(ValidationError):
            ExperimentConfig(alpha=2.0).validate()
        with self.assertRaises(ValidationError):
            ExperimentConfig.from_dict({"unknown_key": 1})

    def test_runner_result_shape(self):
        result = ExperimentRunner().run(ExperimentConfig(
            name="shape", environment="gridworld", episodes=60,
            evaluation_episodes=10, seed=1,
        ))
        for key in ("name", "config", "summary", "evaluation", "rewards", "agent_state"):
            self.assertIn(key, result)
        self.assertEqual(len(result["rewards"]), 60)
        json.dumps(result)  # must be JSON-serialisable

    def test_runner_reproducible(self):
        config = ExperimentConfig(episodes=50, evaluation_episodes=5, seed=9)
        first = ExperimentRunner().run(config)
        second = ExperimentRunner().run(config)
        self.assertEqual(first["rewards"], second["rewards"])

    def test_sweep_sorts_by_evaluation(self):
        base = ExperimentConfig(name="sweep", environment="lineworld",
                                episodes=80, evaluation_episodes=10, seed=4)
        results = ExperimentRunner().sweep(base, ["random", "q-learning"])
        self.assertEqual(len(results), 2)
        self.assertGreaterEqual(results[0]["evaluation"]["mean_reward"],
                                results[1]["evaluation"]["mean_reward"])


class TestAPI(unittest.TestCase):
    def test_health_and_catalogue(self):
        api = LabAPI()
        health = api.health()
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["environments"], 6)
        catalogue = api.catalogue()
        self.assertEqual(len(catalogue["agents"]), 7)
        self.assertEqual(len(catalogue["bandit_solvers"]), 5)

    def test_run_experiment_and_bandit(self):
        api = LabAPI()
        result = api.run_experiment(environment="lineworld", episodes=60,
                                    evaluation_episodes=10, seed=2)
        self.assertIn("mean_reward", result["evaluation"])
        bandit = api.run_bandit(solver="ucb", steps=200, seed=2)
        self.assertIn("cumulative_regret", bandit["summary"])
        self.assertEqual(bandit["summary"]["best_arm"], 2)

    def test_compare_and_optimal_and_demo(self):
        api = LabAPI()
        comparison = api.compare(episodes=150, evaluation_episodes=10)
        self.assertEqual(len(comparison["rows"]), 4)
        self.assertIn("Rank", comparison["table"])
        optimal = api.optimal_gridworld(width=3, height=3)
        self.assertIn("start_value", optimal)
        demo = api.demo(episodes=80)
        self.assertIn("curve", demo)
        self.assertIn("# demo-gridworld", demo["report"])

    def test_api_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            api = LabAPI(store_directory=tmp)
            result = api.run_experiment(name="stored", environment="lineworld",
                                        episodes=30, evaluation_episodes=5, seed=1)
            api.save_experiment(result)
            loaded = api.load_experiment("stored")
            self.assertEqual(loaded["name"], "stored")
            self.assertEqual(len(api.list_saved_experiments()), 1)

    def test_create_environment_and_agent(self):
        api = LabAPI()
        env = api.create_environment("cliff-walking")
        self.assertEqual(env.name, "cliff-walking")
        agent = api.create_agent("sarsa", n_actions=4)
        self.assertEqual(agent.name, "sarsa")


class TestCLI(unittest.TestCase):
    def run_cli(self, argv):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = cli_main(argv)
        return code, buffer.getvalue()

    def test_health_and_lists(self):
        code, out = self.run_cli(["health"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["status"], "ok")
        code, out = self.run_cli(["list-envs"])
        self.assertIn("gridworld", out)
        code, out = self.run_cli(["list-agents"])
        self.assertIn("q-learning", out)
        self.assertIn("ucb", out)

    def test_train_json_and_bandit(self):
        code, out = self.run_cli([
            "train", "--env", "lineworld", "--episodes", "40", "--json",
        ])
        self.assertEqual(code, 0)
        self.assertIn("summary", json.loads(out))
        code, out = self.run_cli(["bandit", "--solver", "ucb", "--steps", "100"])
        self.assertEqual(code, 0)
        self.assertIn("cumulative_regret", out)

    def test_compare_optimal_demo(self):
        code, out = self.run_cli(["compare", "--episodes", "80"])
        self.assertEqual(code, 0)
        self.assertIn("Rank", out)
        code, out = self.run_cli(["optimal", "--width", "3", "--height", "3"])
        self.assertIn("start_value", json.loads(out))
        code, out = self.run_cli(["demo", "--episodes", "60"])
        self.assertIn("demo-gridworld", out)

    def test_invalid_command_option_returns_2(self):
        buffer = io.StringIO()
        with contextlib.redirect_stderr(buffer):
            code = cli_main(["train", "--env", "nope", "--episodes", "5"])
        self.assertEqual(code, 2)
        self.assertIn("error:", buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
