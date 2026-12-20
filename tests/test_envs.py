import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rl_lab.envs import (
    CliffWalking, FrozenLakeLite, GridWorld, LineWorld, MultiArmedBandit,
    TaxiLite, list_envs, make_env,
)
from rl_lab.errors import EnvironmentError


class TestGridWorld(unittest.TestCase):
    def test_reset_and_move(self):
        env = GridWorld()
        self.assertEqual(env.reset(seed=1), (0, 0))
        state, reward, done, info = env.step(1)  # right
        self.assertEqual(state, (1, 0))
        self.assertFalse(done)
        self.assertFalse(info["hit_wall"])

    def test_wall_bump(self):
        env = GridWorld(walls=[(1, 0)])
        env.reset()
        state, reward, done, info = env.step(1)
        self.assertEqual(state, (0, 0))
        self.assertTrue(info["hit_wall"])
        self.assertEqual(reward, env.wall_reward)

    def test_goal_reward_and_done(self):
        env = GridWorld(width=2, height=2)
        env.reset()
        env.step(1)
        state, reward, done, info = env.step(2)  # down into goal
        self.assertEqual(state, (1, 1))
        self.assertTrue(done)
        self.assertTrue(info["reached_goal"])
        self.assertEqual(reward, env.goal_reward)

    def test_invalid_action_and_step_after_done(self):
        env = GridWorld(width=2, height=2)
        env.reset()
        with self.assertRaises(EnvironmentError):
            env.step(9)
        env.step(1)
        env.step(2)
        with self.assertRaises(EnvironmentError):
            env.step(0)

    def test_render_contains_markers(self):
        rendered = GridWorld().render()
        self.assertIn("A", rendered)
        self.assertIn("G", rendered)

    def test_invalid_layout_rejected(self):
        with self.assertRaises(EnvironmentError):
            GridWorld(start=(0, 0), goal=(0, 0))
        with self.assertRaises(EnvironmentError):
            GridWorld(walls=[(0, 0)])


class TestOtherEnvs(unittest.TestCase):
    def test_lineworld(self):
        env = LineWorld(length=3)
        self.assertEqual(env.reset(), 0)
        env.step(1)
        state, reward, done, info = env.step(1)
        self.assertEqual(state, 2)
        self.assertTrue(done)

    def test_cliff_fall(self):
        env = CliffWalking()
        env.reset()
        state, reward, done, info = env.step(1)  # right, onto the cliff
        self.assertTrue(info["fell"])
        self.assertEqual(reward, -100.0)
        self.assertEqual(state, env.start)
        self.assertFalse(done)

    def test_cliff_safe_route(self):
        env = CliffWalking()
        env.reset()
        env.step(0)  # up
        for _ in range(11):
            state, reward, done, info = env.step(1)
        state, reward, done, info = env.step(2)  # down into goal
        self.assertTrue(done)
        self.assertTrue(info["reached_goal"])

    def test_frozen_lake_hole_and_goal(self):
        env = FrozenLakeLite(layout=["SH", "FG"], slip=0.0)
        env.reset()
        _s, _r, done, info = env.step(1)
        self.assertTrue(done)
        self.assertTrue(info["in_hole"])
        env.reset()
        env.step(2)
        _s, reward, done, info = env.step(1)
        self.assertTrue(info["reached_goal"])
        self.assertEqual(reward, 1.0)

    def test_frozen_lake_bad_layout(self):
        with self.assertRaises(EnvironmentError):
            FrozenLakeLite(layout=["SXF", "FFG"])

    def test_bandit_regret_and_best_arm(self):
        bandit = MultiArmedBandit(means=[0.1, 0.9], std=0.0, seed=1)
        self.assertEqual(bandit.best_arm, 1)
        bandit.reset()
        _s, reward, _d, info = bandit.step(0)
        self.assertAlmostEqual(reward, 0.1)
        self.assertAlmostEqual(info["regret"], 0.8)
        self.assertFalse(info["optimal"])

    def test_taxi_delivery(self):
        env = TaxiLite(width=2, height=2, passenger=(0, 1), depot=(1, 0))
        env.reset()
        env.step(2)                      # down to passenger
        _s, reward, _d, info = env.step(4)
        self.assertEqual(info["event"], "pickup")
        env.step(0)                      # up
        env.step(1)                      # right to depot
        _s, reward, done, info = env.step(4)
        self.assertTrue(done)
        self.assertTrue(info["delivered"])
        self.assertEqual(reward, 10.0)

    def test_taxi_invalid_interact(self):
        env = TaxiLite()
        env.reset()
        _s, reward, _d, info = env.step(4)
        self.assertEqual(info["event"], "invalid-interact")
        self.assertEqual(reward, -1.0)

    def test_factory_and_listing(self):
        self.assertEqual(len(list_envs()), 6)
        self.assertIsInstance(make_env("gridworld"), GridWorld)
        with self.assertRaises(EnvironmentError):
            make_env("nope")

    def test_truncation(self):
        env = GridWorld(max_steps=2)
        env.reset()
        env.step(1)
        _s, _r, done, info = env.step(3)
        self.assertTrue(done)
        self.assertTrue(info["truncated"])


if __name__ == "__main__":
    unittest.main()
