import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rl_lab.agents import QLearningAgent, RandomAgent
from rl_lab.envs import GridWorld, LineWorld
from rl_lab.evaluation import (
    compare_agents, evaluate_agent, policy_agreement, value_iteration_gridworld,
)
from rl_lab.metrics import (
    EpisodeResult, RunningMean, area_under_curve, cumulative_regret,
    moving_average, summarise_episodes, summarise_rewards,
)
from rl_lab.schedules import epsilon_schedule
from rl_lab.training import EarlyStopping, Trainer, train_agent


class TestMetrics(unittest.TestCase):
    def test_running_mean(self):
        stats = RunningMean().extend([1, 2, 3, 4])
        self.assertEqual(stats.count, 4)
        self.assertAlmostEqual(stats.mean, 2.5)
        self.assertEqual(stats.summary()["max"], 4.0)

    def test_moving_average(self):
        self.assertEqual(moving_average([1, 2, 3], window=2), [1.0, 1.5, 2.5])

    def test_summarise_rewards(self):
        summary = summarise_rewards([1.0, 3.0, 2.0])
        self.assertEqual(summary["count"], 3)
        self.assertEqual(summary["max"], 3.0)
        self.assertEqual(summary["best_episode"], 1)

    def test_summarise_episodes(self):
        results = [EpisodeResult(i, float(i), 5, success=i >= 5) for i in range(10)]
        summary = summarise_episodes(results, tail=5)
        self.assertEqual(summary["episodes"], 10)
        self.assertAlmostEqual(summary["success_rate"], 0.5)
        self.assertGreater(summary["improvement"], 0)

    def test_regret_and_area(self):
        self.assertEqual(cumulative_regret([1, 2, 3]), [1.0, 3.0, 6.0])
        self.assertAlmostEqual(area_under_curve([0, 2, 0]), 2.0)


class TestTraining(unittest.TestCase):
    def test_trainer_history_and_callbacks(self):
        seen = []
        trainer = Trainer(LineWorld(), QLearningAgent(2, epsilon=0.2, seed=1),
                          callbacks=[lambda ep, res, tr: seen.append(ep)])
        history = trainer.train(50, seed=1)
        self.assertEqual(len(history.episodes), 50)
        self.assertEqual(seen, list(range(50)))
        self.assertEqual(len(history.rewards), 50)

    def test_epsilon_schedule_applied(self):
        agent = QLearningAgent(4, epsilon=1.0, seed=1)
        trainer = Trainer(GridWorld(), agent,
                          epsilon_schedule=epsilon_schedule("linear", 1.0, 0.0, 10))
        trainer.train(11, seed=1)
        self.assertAlmostEqual(agent.epsilon, 0.0)

    def test_reproducible_training(self):
        def run():
            trainer = Trainer(GridWorld(), QLearningAgent(4, epsilon=0.2, seed=5))
            return trainer.train(60, seed=5).rewards
        self.assertEqual(run(), run())

    def test_train_agent_helper(self):
        history = train_agent(LineWorld(), QLearningAgent(2, seed=1), episodes=30, seed=1)
        self.assertEqual(len(history.episodes), 30)

    def test_early_stopping_flags_plateau(self):
        stopper = EarlyStopping(patience=5, window=3)
        for episode in range(30):
            stopper(episode, EpisodeResult(episode, 1.0, 5), None)
        self.assertTrue(stopper.should_stop)


class TestEvaluation(unittest.TestCase):
    def test_value_iteration_optimum(self):
        env = GridWorld(width=3, height=3)
        result = value_iteration_gridworld(env, gamma=1.0)
        # 4 moves: three step costs of -0.1 then +10 at the goal.
        self.assertAlmostEqual(result["start_value"], 9.7, places=4)
        self.assertIn(result["optimal_first_action"], (1, 2))

    def test_policy_agreement(self):
        env = GridWorld(width=3, height=3)
        reference = value_iteration_gridworld(env)["policy"]
        agent = QLearningAgent(4, epsilon=0.0)
        for state, action in reference.items():
            agent.q_values(state)[action] = 1.0
        self.assertAlmostEqual(policy_agreement(agent, reference), 1.0)

    def test_evaluate_trained_beats_random(self):
        env = GridWorld()
        agent = QLearningAgent(4, alpha=0.2, epsilon=0.2, seed=3)
        Trainer(env, agent).train(400, seed=3)
        trained = evaluate_agent(lambda: GridWorld(), agent, episodes=30, seed=8)
        random_eval = evaluate_agent(lambda: GridWorld(), RandomAgent(4, seed=8),
                                     episodes=30, seed=8)
        self.assertGreater(trained["mean_reward"], random_eval["mean_reward"])
        self.assertGreater(trained["success_rate"], 0.8)

    def test_compare_agents_ranks(self):
        rows = compare_agents(
            lambda: LineWorld(),
            {"random": RandomAgent(2, seed=1)},
            episodes=10, seed=1,
        )
        self.assertEqual(rows[0]["rank"], 1)
        self.assertEqual(rows[0]["agent"], "random")


if __name__ == "__main__":
    unittest.main()
