import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from lesions.study import Candidate, candidates, run_one


class StudyRestartTest(unittest.TestCase):
    def test_interrupted_candidate_is_retried_and_completed_candidates_are_reused(self):
        data = SimpleNamespace(manifest_hash="manifest", images_hash="pixels", trainer_hash="trainer",
                               data=None, images=None)
        first = Candidate("scratch", 5, 0, 0.001)
        second = Candidate("pretrained", 5, 0, 0.001)
        calls = []

        def fit(**kwargs):
            calls.append(kwargs["model"])
            kwargs["output"].write_bytes(b"checkpoint fixture")
            if len(calls) == 2:
                raise KeyboardInterrupt
            return dict(best_epoch=5, val_balanced_accuracy=0.25, history=[])

        with tempfile.TemporaryDirectory() as tmp, patch("lesions.study.models.fit", side_effect=fit):
            directory = Path(tmp)
            self.assertTrue(run_one(data, first, directory)[1])
            with self.assertRaises(KeyboardInterrupt):
                run_one(data, second, directory)
            self.assertFalse((directory / second.key / "fit.json").exists())
            self.assertEqual([run_one(data, c, directory)[1] for c in (first, second)], [False, True])
            self.assertEqual([run_one(data, c, directory)[1] for c in (first, second)], [False, False])
            self.assertEqual(calls, ["scratch", "pretrained", "pretrained"])
            data.manifest_hash = "different"
            with self.assertRaisesRegex(ValueError, "different data"):
                run_one(data, first, directory)

    def test_expected_registrations(self):
        registered = list(candidates())
        self.assertEqual(len({c.key for c in registered}), 165)
        self.assertEqual(sum(c.model == "metadata" for c in registered), 45)
        for shots in (5, 50):
            self.assertEqual(sum(c.condition != "base" and c.shots == shots for c in registered), 15)
