import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rl_lab.bandits import list_bandit_solvers, make_bandit_solver
from rl_lab.envs import MultiArmedBandit
from rl_lab.policies import EpsilonGreedyPolicy, GreedyPolicy, SoftmaxPolicy
from rl_lab.replay import ReplayBuffer
from rl_lab.rng import RNG
from rl_lab.schedules import (
    ConstantSchedule, ExponentialDecaySchedule, LinearDecaySchedule,
    StepDecaySchedule, epsilon_schedule,
)


class TestBandits(unittest.TestCase):
    def test_listing_and_factory(self):
        self.assertEqual(len(list_bandit_solvers()), 5)
        for name in list_bandit_solvers():
            self.assertEqual(make_bandit_solver(name, 3).n_arms, 3)

    def test_epsilon_greedy_learns_best_arm(self):
        bandit = MultiArmedBandit(means=[0.0, 1.0], std=0.1, seed=3)
        solver = make_bandit_solver("epsilon-greedy", 2, epsilon=0.05, seed=3)
        result = solver.run(bandit, steps=500)
        self.assertEqual(result["best_arm_estimate"], 1)
        self.assertGreater(result["optimal_fraction"], 0.7)

    def test_ucb_explores_each_arm_first(self):
        solver = make_bandit_solver("ucb", 3, seed=1)
        pulled = []
        for _ in range(3):
            arm = solver.select()
            pulled.append(arm)
            solver.update(arm, 0.0)
        self.assertEqual(sorted(pulled), [0, 1, 2])

    def test_ucb_low_regret(self):
        bandit = MultiArmedBandit(means=[0.2, 0.5, 0.9], std=0.5, seed=4)
        solver = make_bandit_solver("ucb", 3, seed=4)
        result = solver.run(bandit, steps=1000)
        self.assertEqual(result["best_arm_estimate"], 2)
        self.assertLess(result["cumulative_regret"], 120)

    def test_thompson_posterior_moves(self):
        solver = make_bandit_solver("thompson-sampling", 2, seed=1)
        for _ in range(20):
            solver.update(1, 1.0)
        mean, std = solver.posterior(1)
        self.assertGreater(mean, 0.5)
        self.assertLess(std, 1.0)

    def test_softmax_probabilities_sum_to_one(self):
        solver = make_bandit_solver("softmax", 4, temperature=0.5, seed=1)
        solver.update(0, 2.0)
        probs = solver.probabilities()
        self.assertAlmostEqual(sum(probs), 1.0)
        self.assertEqual(max(range(4), key=lambda i: probs[i]), 0)

    def test_gradient_bandit_preferences(self):
        solver = make_bandit_solver("gradient", 2, alpha=0.2, seed=1)
        for _ in range(30):
            solver.update(1, 1.0)
            solver.update(0, 0.0)
        self.assertGreater(solver.probabilities()[1], 0.5)


class TestPoliciesAndSchedules(unittest.TestCase):
    def test_greedy_policy(self):
        policy = GreedyPolicy()
        self.assertEqual(policy.select([1, 5, 2]), 1)
        self.assertEqual(policy.probabilities([1, 5, 2]), [0.0, 1.0, 0.0])

    def test_epsilon_greedy_probabilities(self):
        policy = EpsilonGreedyPolicy(0.2)
        probs = policy.probabilities([0.0, 10.0])
        self.assertAlmostEqual(sum(probs), 1.0)
        self.assertAlmostEqual(probs[1], 0.9)

    def test_softmax_policy_prefers_best(self):
        policy = SoftmaxPolicy(temperature=0.5)
        probs = policy.probabilities([0.0, 1.0, 2.0])
        self.assertGreater(probs[2], probs[1])
        self.assertGreater(probs[1], probs[0])

    def test_schedules(self):
        self.assertEqual(ConstantSchedule(0.3).value_at(99), 0.3)
        linear = LinearDecaySchedule(1.0, 0.0, 100)
        self.assertAlmostEqual(linear.value_at(0), 1.0)
        self.assertAlmostEqual(linear.value_at(50), 0.5)
        self.assertAlmostEqual(linear.value_at(500), 0.0)
        expo = ExponentialDecaySchedule(1.0, 0.5, minimum=0.01)
        self.assertAlmostEqual(expo.value_at(2), 0.25)
        self.assertEqual(expo.value_at(100), 0.01)
        step = StepDecaySchedule(1.0, 0.5, period=10)
        self.assertAlmostEqual(step.value_at(25), 0.25)

    def test_epsilon_schedule_factory(self):
        for kind in ("constant", "linear", "exponential", "step", "inverse"):
            schedule = epsilon_schedule(kind, start=1.0, end=0.01, steps=100)
            self.assertGreaterEqual(schedule.value_at(0), schedule.value_at(100))


class TestReplay(unittest.TestCase):
    def test_add_sample_and_capacity(self):
        buffer = ReplayBuffer(capacity=3, seed=1)
        for i in range(5):
            buffer.add(i, 0, float(i), i + 1, False)
        self.assertEqual(len(buffer), 3)
        self.assertEqual(buffer.total_added, 5)
        sample = buffer.sample(2)
        self.assertEqual(len(sample), 2)
        self.assertEqual(buffer.latest(1)[0].state, 4)

    def test_prioritised_sample_and_stats(self):
        buffer = ReplayBuffer(capacity=10, seed=1)
        buffer.add("a", 0, 1.0, "b", True, priority=10.0)
        buffer.add("b", 1, 0.0, "c", False, priority=0.1)
        self.assertEqual(len(buffer.sample_prioritised(3)), 3)
        stats = buffer.stats()
        self.assertEqual(stats["size"], 2)
        self.assertAlmostEqual(stats["terminal_fraction"], 0.5)

    def test_sample_too_many_raises(self):
        buffer = ReplayBuffer(capacity=10)
        buffer.add("a", 0, 0.0, "b", False)
        with self.assertRaises(Exception):
            buffer.sample(5)


if __name__ == "__main__":
    unittest.main()
