import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rl_lab.errors import ValidationError
from rl_lab.rng import RNG
from rl_lab.spaces import Box, Discrete, MultiDiscrete
from rl_lab.utils import argmax, discounted_return, one_hot, parse_state_key, softmax, state_key
from rl_lab.validation import (
    ensure_choice, ensure_coordinate, ensure_float_list, ensure_gamma,
    ensure_int, ensure_name, ensure_probability,
)


class TestValidation(unittest.TestCase):
    def test_probability_bounds(self):
        self.assertEqual(ensure_probability(0.5), 0.5)
        with self.assertRaises(ValidationError):
            ensure_probability(1.5)
        with self.assertRaises(ValidationError):
            ensure_probability(-0.1)

    def test_gamma(self):
        self.assertEqual(ensure_gamma(1), 1.0)
        with self.assertRaises(ValidationError):
            ensure_gamma(1.01)

    def test_int_rejects_bool_and_float(self):
        self.assertEqual(ensure_int(3, minimum=1), 3)
        with self.assertRaises(ValidationError):
            ensure_int(True)
        with self.assertRaises(ValidationError):
            ensure_int(2.5)

    def test_name_and_choice(self):
        self.assertEqual(ensure_name("  run-1 "), "run-1")
        with self.assertRaises(ValidationError):
            ensure_name("   ")
        self.assertEqual(ensure_choice("a", ["a", "b"]), "a")
        with self.assertRaises(ValidationError):
            ensure_choice("c", ["a", "b"])

    def test_float_list_and_coordinate(self):
        self.assertEqual(ensure_float_list([1, 2.5]), [1.0, 2.5])
        self.assertEqual(ensure_coordinate([1, 2]), (1, 2))
        with self.assertRaises(ValidationError):
            ensure_coordinate([1, 2, 3])


class TestSpaces(unittest.TestCase):
    def test_discrete(self):
        space = Discrete(4)
        self.assertTrue(space.contains(0))
        self.assertTrue(3 in space)
        self.assertFalse(space.contains(4))
        self.assertFalse(space.contains(True))
        self.assertIn(space.sample(RNG(1)), range(4))
        self.assertEqual(space.to_list(), [0, 1, 2, 3])

    def test_discrete_rejects_zero(self):
        with self.assertRaises(ValidationError):
            Discrete(0)

    def test_box(self):
        box = Box(low=[-1, 0], high=[1, 2])
        self.assertTrue(box.contains([0.5, 1.5]))
        self.assertFalse(box.contains([2, 1]))
        self.assertEqual(box.clip([5, -5]), [1.0, 0.0])
        sample = box.sample(RNG(2))
        self.assertTrue(box.contains(sample))

    def test_box_rejects_inverted_bounds(self):
        with self.assertRaises(ValidationError):
            Box(low=[2], high=[1])

    def test_multi_discrete(self):
        space = MultiDiscrete([3, 4])
        self.assertEqual(space.size, 12)
        self.assertTrue(space.contains((2, 3)))
        self.assertFalse(space.contains((3, 0)))
        self.assertTrue(space.contains(space.sample(RNG(3))))


class TestRNGAndUtils(unittest.TestCase):
    def test_rng_reproducible(self):
        a, b = RNG(42), RNG(42)
        self.assertEqual([a.random() for _ in range(5)],
                         [b.random() for _ in range(5)])

    def test_rng_choice_and_sample(self):
        rng = RNG(5)
        self.assertIn(rng.choice(["x", "y"]), ["x", "y"])
        self.assertEqual(len(set(rng.sample(range(20), 5))), 5)
        with self.assertRaises(ValidationError):
            rng.sample([1], 2)

    def test_argmax_softmax_one_hot(self):
        self.assertEqual(argmax([1, 9, 3]), 1)
        probs = softmax([1.0, 2.0, 3.0])
        self.assertAlmostEqual(sum(probs), 1.0)
        self.assertEqual(one_hot(2, 4), [0.0, 0.0, 1.0, 0.0])

    def test_discounted_return(self):
        self.assertAlmostEqual(discounted_return([1, 1, 1], gamma=0.5), 1.75)

    def test_state_key_round_trip(self):
        self.assertEqual(parse_state_key(state_key((3, 4, 1))), (3, 4, 1))
        self.assertEqual(parse_state_key(state_key(7)), 7)


if __name__ == "__main__":
    unittest.main()
