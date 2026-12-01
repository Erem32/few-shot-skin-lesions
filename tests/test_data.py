import unittest

import pandas as pd

from lesions.data import _make_manifest


class ManifestTests(unittest.TestCase):
    def setUp(self):
        labels = ["akiec", "df"]
        rows = [(f"{label}_{i:03}", f"{label}_{i:03}", label, 50, "unknown", "back")
                for label in labels for i in range(90)]
        rows.append(("other_view", "akiec_000", "akiec", 50, "unknown", "back"))
        self.metadata = pd.DataFrame(rows, columns=["image_id", "lesion_id", "dx", "age", "sex", "localization"])
        self.pairs = pd.DataFrame([("other_view.jpg", "akiec_001.jpg")], columns=["from_img", "to_img"])

    def test_corrected_groups_and_nested_draws(self):
        result = _make_manifest(self.metadata, self.pairs)
        shuffled = _make_manifest(self.metadata.sample(frac=1, random_state=8), self.pairs)
        pd.testing.assert_frame_equal(result, shuffled)
        self.assertEqual(len(result), 179)
        self.assertTrue(result.lesion_id.is_unique)
        self.assertEqual(set(result.image_id) & {"akiec_000", "akiec_001", "other_view"}, {"akiec_000"})
        self.assertEqual(result.split.value_counts().to_dict(), {"pool": 127, "test": 35, "val": 17})
        for seed in range(5):
            rank = result[f"rank_{seed}"]
            self.assertTrue(rank.notna().equals(result.split.eq("pool")))
            smaller = set()
            for shots in (5, 10, 50):
                subset = result[rank.le(shots)]
                self.assertEqual(subset.dx.value_counts().to_dict(), {"df": shots, "akiec": shots})
                self.assertTrue(smaller.issubset(subset.image_id))
                smaller = set(subset.image_id)

    def test_conflicting_diagnosis_is_rejected(self):
        pairs = pd.DataFrame([("df_001.jpg", "akiec_001.jpg")], columns=["from_img", "to_img"])
        with self.assertRaisesRegex(ValueError, "conflicting diagnoses"):
            _make_manifest(self.metadata, pairs)


if __name__ == "__main__":
    unittest.main()
