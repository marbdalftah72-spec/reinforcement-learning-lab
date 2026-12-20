import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rl_lab.agents import QLearningAgent
from rl_lab.errors import PersistenceError, RegistryError
from rl_lab.experiment import ExperimentConfig, ExperimentRunner
from rl_lab.persistence import ExperimentStore, load_agent, load_json, save_agent, save_json, slugify
from rl_lab.registry import Registry, build_default_registries
from rl_lab.reporting import (
    ascii_curve, comparison_table, csv_report, html_report, markdown_report,
    write_report,
)


def small_result():
    return ExperimentRunner().run(ExperimentConfig(
        name="tiny run", environment="lineworld", agent="q-learning",
        episodes=40, evaluation_episodes=10, seed=2,
    ))


class TestPersistence(unittest.TestCase):
    def test_json_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "nested", "data.json")
            save_json({"a": [1, 2]}, path)
            self.assertEqual(load_json(path), {"a": [1, 2]})

    def test_load_missing_raises(self):
        with self.assertRaises(PersistenceError):
            load_json("/nonexistent/definitely/missing.json")

    def test_agent_round_trip(self):
        agent = QLearningAgent(4, epsilon=0.0)
        agent.update((0, 0), 1, 10.0, (1, 1), True)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "agent.json")
            save_agent(agent, path)
            restored = load_agent(path)
        self.assertEqual(restored.q_values((0, 0)), agent.q_values((0, 0)))

    def test_experiment_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ExperimentStore(tmp)
            result = small_result()
            store.save("tiny run", result)
            self.assertTrue(store.exists("tiny run"))
            self.assertEqual(store.list_experiments(), ["tiny-run"])
            loaded = store.load("tiny run")
            self.assertEqual(loaded["name"], "tiny run")
            index = store.index()
            self.assertEqual(index[0]["environment"], "lineworld")
            self.assertTrue(store.delete("tiny run"))
            self.assertFalse(store.exists("tiny run"))

    def test_slugify(self):
        self.assertEqual(slugify("My Run #1!"), "my-run-1")


class TestReporting(unittest.TestCase):
    def test_markdown_report(self):
        report = markdown_report(small_result())
        self.assertIn("# tiny run", report)
        self.assertIn("| Metric | Value |", report)
        self.assertIn("evaluation.mean_reward", report)

    def test_html_report_escapes(self):
        result = small_result()
        result["name"] = "<b>run</b>"
        report = html_report(result)
        self.assertIn("&lt;b&gt;", report)
        self.assertIn("<table>", report)

    def test_csv_report(self):
        text = csv_report([small_result(), small_result()])
        lines = text.strip().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertIn("config.environment", lines[0])

    def test_ascii_curve_and_table(self):
        curve = ascii_curve([float(i) for i in range(50)])
        self.assertIn("*", curve)
        self.assertIn("min=", curve)
        table = comparison_table([
            {"rank": 1, "agent": "q-learning", "mean_reward": 9.0,
             "success_rate": 1.0, "mean_length": 8.0},
        ])
        self.assertIn("q-learning", table)

    def test_write_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "report.md")
            write_report(small_result(), path, fmt="markdown")
            with open(path, encoding="utf-8") as handle:
                self.assertIn("# tiny run", handle.read())
            with self.assertRaises(Exception):
                write_report(small_result(), path, fmt="pdf")


class TestRegistry(unittest.TestCase):
    def test_register_create_and_duplicate(self):
        registry = Registry("thing")
        registry.register("widget", lambda size=1: {"size": size}, "A widget.")
        self.assertIn("widget", registry)
        self.assertEqual(registry.create("widget", size=3), {"size": 3})
        self.assertEqual(registry.describe()[0]["description"], "A widget.")
        with self.assertRaises(RegistryError):
            registry.register("widget", lambda: None)
        with self.assertRaises(RegistryError):
            registry.get("missing")

    def test_default_registries(self):
        registries = build_default_registries()
        self.assertEqual(len(registries["environments"]), 6)
        self.assertEqual(len(registries["agents"]), 7)
        self.assertEqual(len(registries["bandit_solvers"]), 5)
        env = registries["environments"].create("lineworld", length=5)
        self.assertEqual(env.length, 5)


if __name__ == "__main__":
    unittest.main()
