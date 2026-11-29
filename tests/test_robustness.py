"""Additional splits and their summaries."""

import unittest

import numpy as np
import pandas as pd

from src import config, data_loader, evaluation, robustness


class TestSplitsV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frame = data_loader.load_validated()
        cls.frame = frame
        _, cls.y = data_loader.make_features(frame)

    def test_each_seed_gives_a_different_split(self):
        a = data_loader.create_split(self.y, seed=2024)
        b = data_loader.create_split(self.y, seed=2025)
        self.assertFalse(np.array_equal(a[0], b[0]))

    def test_split_is_reproducible_per_seed(self):
        first = data_loader.create_split(self.y, seed=2026)
        second = data_loader.create_split(self.y, seed=2026)
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])

    def test_each_split_is_disjoint_stratified_and_complete(self):
        for seed in config.SPLIT_SEEDS_V2:
            train, test = data_loader.create_split(self.y, seed=seed)
            self.assertEqual(len(np.intersect1d(train, test)), 0)
            self.assertEqual(len(train) + len(test), len(self.y))
            self.assertAlmostEqual(float(self.y.iloc[test].mean()), float(self.y.mean()), delta=0.01)
            self.assertAlmostEqual(len(test) / len(self.y), config.TEST_SIZE, places=6)

    def test_seed_42_keeps_its_original_file(self):
        train, test = data_loader.create_split(self.y, seed=config.RANDOM_STATE)
        stored_train, stored_test = data_loader.load_split(config.SPLIT_FILE)
        np.testing.assert_array_equal(train, stored_train)
        np.testing.assert_array_equal(test, stored_test)

    def test_deltas_are_built_within_a_split(self):
        per_split = pd.DataFrame(
            [
                {"split_seed": 1, "condition_id": "A", "condition": "original", "mean_f1": 0.60},
                {"split_seed": 1, "condition_id": "A_clip", "condition": "clean + clipping", "mean_f1": 0.58},
                {"split_seed": 1, "condition_id": "M_B", "condition": "missing 20%", "mean_f1": 0.35},
                {"split_seed": 1, "condition_id": "M_C", "condition": "missing 20% + imputation", "mean_f1": 0.40},
                {"split_seed": 1, "condition_id": "N_B", "condition": "noise 20%", "mean_f1": 0.34},
                {"split_seed": 1, "condition_id": "N_C", "condition": "noise 20% + clipping", "mean_f1": 0.30},
            ]
        )
        deltas = robustness.build_deltas(per_split).set_index("comparison")["delta_f1"]
        self.assertAlmostEqual(deltas["imputation_under_missingness"], 0.05)
        self.assertAlmostEqual(deltas["clipping_under_noise"], -0.04)
        self.assertAlmostEqual(deltas["clipping_on_clean_data"], -0.02)

    def test_direction_counts(self):
        deltas = pd.DataFrame(
            [
                {"split_seed": i, "comparison": "c", "delta_f1": v}
                for i, v in enumerate([0.1, -0.1, 0.2, 0.0, -0.2])
            ]
        )
        counts = robustness.direction_counts(deltas).iloc[0]
        self.assertEqual(counts["n_positive"], 2)
        self.assertEqual(counts["n_negative"], 2)
        self.assertEqual(counts["n_zero"], 1)

    def test_summary_across_splits_reports_range(self):
        per_split = pd.DataFrame(
            [
                {"split_seed": s, "condition_id": "A", "condition": "original",
                 **{f"mean_{m}": v for m in evaluation.METRIC_COLUMNS}}
                for s, v in [(1, 0.5), (2, 0.7), (3, 0.6)]
            ]
        )
        summary = robustness.summarise_across_splits(per_split)
        row = summary.iloc[0]
        self.assertEqual(row["n_splits"], 3)
        self.assertAlmostEqual(row["mean_f1"], 0.6)
        self.assertAlmostEqual(row["min_f1"], 0.5)
        self.assertAlmostEqual(row["max_f1"], 0.7)


if __name__ == "__main__":
    unittest.main()
