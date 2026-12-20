import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rl_lab.agents import (
    DynaQAgent, MonteCarloAgent, QLearningAgent, RandomAgent, SarsaAgent,
    list_agents, make_agent,
)
from rl_lab.envs import GridWorld
from rl_lab.errors import AgentError
from rl_lab.training import Trainer


class TestAgents(unittest.TestCase):
    def test_q_learning_update_math(self):
        agent = QLearningAgent(4, alpha=0.5, gamma=1.0, epsilon=0.0)
        agent.q_values((1, 0))[2] = 4.0
        agent.update((0, 0), 1, 1.0, (1, 0), False)
        # target = 1 + 4 = 5; Q moves halfway from 0 -> 2.5
        self.assertAlmostEqual(agent.q_values((0, 0))[1], 2.5)

    def test_terminal_update_ignores_bootstrap(self):
        agent = QLearningAgent(4, alpha=1.0, gamma=0.99, epsilon=0.0)
        agent.update((0, 0), 1, 10.0, (4, 4), True)
        self.assertAlmostEqual(agent.q_values((0, 0))[1], 10.0)

    def test_sarsa_uses_next_action(self):
        agent = SarsaAgent(4, alpha=1.0, gamma=1.0, epsilon=0.0)
        agent.q_values((1, 0))[0] = 3.0
        agent.q_values((1, 0))[2] = 9.0
        agent.update((0, 0), 1, 0.0, (1, 0), False, next_action=0)
        self.assertAlmostEqual(agent.q_values((0, 0))[1], 3.0)

    def test_expected_sarsa_between_min_and_max(self):
        agent = make_agent("expected-sarsa", 2, alpha=1.0, gamma=1.0, epsilon=0.5)
        agent.q_values("s2")[0] = 0.0
        agent.q_values("s2")[1] = 10.0
        agent.update("s1", 0, 0.0, "s2", False)
        # probs: greedy action 0.75, other 0.25 -> expected 7.5
        self.assertAlmostEqual(agent.q_values("s1")[0], 7.5)

    def test_greedy_action_and_value(self):
        agent = QLearningAgent(3, epsilon=0.0)
        agent.q_values("s")[2] = 5.0
        self.assertEqual(agent.greedy_action("s"), 2)
        self.assertEqual(agent.value("s"), 5.0)
        self.assertEqual(agent.act("s", explore=False), 2)

    def test_invalid_action_rejected(self):
        agent = QLearningAgent(2)
        with self.assertRaises(AgentError):
            agent.update("s", 5, 0.0, "s2", False)

    def test_factory_and_listing(self):
        self.assertEqual(len(list_agents()), 7)
        for name in list_agents():
            self.assertEqual(make_agent(name, 4).n_actions, 4)
        with self.assertRaises(AgentError):
            make_agent("nope", 4)

    def test_serialisation_round_trip(self):
        agent = QLearningAgent(4, alpha=0.3, epsilon=0.0)
        agent.update((0, 0), 1, 10.0, (1, 1), True)
        restored = QLearningAgent.from_dict(agent.to_dict())
        self.assertEqual(restored.q_values((0, 0)), agent.q_values((0, 0)))
        self.assertEqual(restored.alpha, 0.3)

    def test_dyna_q_plans_with_model(self):
        agent = DynaQAgent(4, alpha=0.5, gamma=1.0, epsilon=0.0, planning_steps=5, seed=1)
        agent.update((0, 0), 1, 10.0, (1, 1), True)
        self.assertIn(((0, 0), 1), agent.model)
        self.assertGreater(agent.q_values((0, 0))[1], 5.0)  # planning raised it further

    def test_monte_carlo_learns_episode(self):
        agent = MonteCarloAgent(2, gamma=1.0, epsilon=0.0)
        transitions = [("s0", 1, 1.0, "s1", False), ("s1", 1, 2.0, "s2", True)]
        agent.learn_episode(transitions)
        self.assertAlmostEqual(agent.q_values("s1")[1], 2.0)
        self.assertAlmostEqual(agent.q_values("s0")[1], 3.0)

    def test_random_agent_never_learns(self):
        agent = RandomAgent(4, seed=1)
        agent.update("s", 0, 100.0, "s2", True)
        self.assertEqual(agent.q_values("s"), [0.0] * 4)
        self.assertIn(agent.act("s"), range(4))

    def test_double_q_learning_updates(self):
        agent = make_agent("double-q-learning", 4, alpha=1.0, gamma=1.0, epsilon=0.0, seed=2)
        agent.update("s", 0, 5.0, "s2", True)
        self.assertGreater(max(agent.q_values("s")), 0.0)

    def test_training_improves_gridworld(self):
        env = GridWorld()
        agent = QLearningAgent(4, alpha=0.2, epsilon=0.2, seed=7)
        trainer = Trainer(env, agent)
        history = trainer.train(400, seed=7)
        summary = history.summary()
        self.assertGreater(summary["last_window_mean"], summary["first_window_mean"])
        evaluation = trainer.evaluate(30, seed=99)
        self.assertGreater(evaluation["success_rate"], 0.8)


if __name__ == "__main__":
    unittest.main()
