import unittest

import numpy as np
import torch

from lesions.ablation import DEFAULT_RATE, PLAIN, RATES, group
from lesions.models import _augment


class AblationTest(unittest.TestCase):
    def test_baseline_changes_only_rate_across_the_sweep(self):
        baseline = group(PLAIN, DEFAULT_RATE)
        for rate in RATES:
            trial = group(PLAIN, rate)
            self.assertEqual([c.repeat for c in trial], list(range(5)))
            for original, candidate in zip(baseline, trial):
                self.assertEqual(candidate.shots, 5)
                self.assertEqual((candidate.condition, candidate.model, candidate.epochs),
                                 (original.condition, original.model, original.epochs))
                self.assertEqual(candidate.setting, rate)

    def test_rotation_only_uses_the_same_turns_without_consuming_flips(self):
        original = torch.arange(64).reshape(4, 1, 4, 4).float()
        flips = np.random.default_rng(7)
        turns = np.random.default_rng(1)
        expected_turns = np.random.default_rng(1).integers(4, size=4)
        expected = torch.stack([pixels.rot90(int(k), (-2, -1))
                                for pixels, k in zip(original, expected_turns)])
        actual = _augment(original, "rotation", flips, turns)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(flips.random(), np.random.default_rng(7).random())

    def test_lighting_does_not_change_the_sequence_of_turns(self):
        image = torch.ones((4, 3, 4, 4))
        turns_only, with_lighting = np.random.default_rng(1), np.random.default_rng(1)
        flips_a, flips_b = np.random.default_rng(7), np.random.default_rng(7)
        lighting = np.random.default_rng(2)
        for _ in range(3):
            _augment(image, "flips_rotation", flips_a, turns_only)
            _augment(image, "extended", flips_b, with_lighting, lighting)
        self.assertEqual(turns_only.random(), with_lighting.random())
