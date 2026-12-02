"""Regression vectors from the v0.3.0 JAX baseline (partitionable Threefry)."""

import json
import unittest
from pathlib import Path

import numpy as np

from fastwn2.noise import member_key, step_noise


class TestRolloutNoise(unittest.TestCase):
    def test_seed_width_matches_reference(self):
        self.assertEqual(member_key(1 << 32, 1), member_key(0, 1))
        self.assertEqual(member_key(-1, 0), member_key(0xFFFFFFFF, 0))

    def test_two_steps_two_batch_items(self):
        fixture = json.loads(
            Path(__file__).with_name("noise_reference.json").read_text()
        )
        key = member_key(fixture["seed"], fixture["member"])
        for expected in fixture["samples"]:
            key, result = step_noise(key, len(expected))
            np.testing.assert_allclose(result.numpy(), expected, rtol=0, atol=1e-6)
