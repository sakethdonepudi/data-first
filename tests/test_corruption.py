"""Corruption must be reproducible, correctly measured, and confined to training features."""

import unittest

import numpy as np
import pandas as pd

from src import config, corruption, data_loader


class TestCorruption(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frame = data_loader.load_validated()
        X_train, X_test, cls.y_train, cls.y_test, _ = data_loader.get_train_test(frame)
        cls.X_train = X_train
        cls.X_test = X_test

    def test_missing_is_reproducible_for_a_given_seed(self):
        a, _ = corruption.inject_missing(self.X_train, 0.10, seed=101)
        b, _ = corruption.inject_missing(self.X_train, 0.10, seed=101)
        pd.testing.assert_frame_equal(a, b)

    def test_different_seeds_give_different_corruption(self):
        a, _ = corruption.inject_missing(self.X_train, 0.10, seed=101)
        b, _ = corruption.inject_missing(self.X_train, 0.10, seed=102)
        self.assertFalse(a.isna().equals(b.isna()))

    def test_missing_rate_means_fraction_of_cells(self):
        rate = 0.10
        corrupted, info = corruption.inject_missing(self.X_train, rate, seed=101)

        n_cells = len(self.X_train) * len(config.NUMERIC_FEATURES)
        expected = int(round(rate * n_cells))
        self.assertEqual(info["n_missing_cells"], expected)
        self.assertEqual(int(corrupted[config.NUMERIC_FEATURES].isna().sum().sum()), expected)
        self.assertEqual(info["n_cells_total"], n_cells)

        # Because cells are sampled independently, affected rows are fewer than
        # cells: this is what distinguishes a cell rate from a row rate.
        self.assertLess(info["n_rows_affected"], expected)
        self.assertGreater(info["n_rows_affected"], expected / len(config.NUMERIC_FEATURES))

    def test_missing_is_confined_to_numeric_features(self):
        corrupted, _ = corruption.inject_missing(self.X_train, 0.20, seed=103)
        pd.testing.assert_series_equal(
            corrupted[config.CATEGORICAL_FEATURES[0]], self.X_train[config.CATEGORICAL_FEATURES[0]]
        )
        # Values that were not removed keep their original value exactly.
        mask = corrupted[config.NUMERIC_FEATURES].notna()
        pd.testing.assert_frame_equal(
            corrupted[config.NUMERIC_FEATURES][mask],
            self.X_train[config.NUMERIC_FEATURES].astype(float)[mask],
        )

    def test_target_is_never_passed_to_corruption(self):
        # Corruption takes only X. This test documents the contract: the target
        # frame is untouched by any corruption call.
        before = self.y_train.copy()
        corruption.corrupt(self.X_train, "missing", seed=101, missing_rate=0.20)
        corruption.corrupt(self.X_train, "noise", seed=101, noise_level=0.20)
        pd.testing.assert_series_equal(self.y_train, before)
        self.assertEqual(int(before.sum()), int(self.y_train.sum()))

    def test_test_set_is_unchanged_by_corruption_of_training_data(self):
        test_before = self.X_test.copy(deep=True)
        corruption.corrupt(self.X_train, "combined", seed=101, missing_rate=0.10, noise_level=0.10)
        pd.testing.assert_frame_equal(self.X_test, test_before)

    def test_noise_is_reproducible(self):
        a, _ = corruption.inject_noise(self.X_train, 0.10, seed=101)
        b, _ = corruption.inject_noise(self.X_train, 0.10, seed=101)
        pd.testing.assert_frame_equal(a, b)

    def test_noise_magnitude_matches_the_requested_level(self):
        level = 0.10
        corrupted, info = corruption.inject_noise(self.X_train, level, seed=101)

        clean = self.X_train[config.NUMERIC_FEATURES].astype(float)
        noise = corrupted[config.NUMERIC_FEATURES] - clean.to_numpy()

        # Allow for the zero floor, which truncates a small part of the noise.
        for column in config.NUMERIC_FEATURES:
            expected_sigma = level * clean[column].std(ddof=1)
            self.assertAlmostEqual(info["sigma"][column], expected_sigma, places=10)
            observed_sigma = noise[column][clean[column] > expected_sigma * 4].std()
            self.assertAlmostEqual(observed_sigma, expected_sigma, delta=expected_sigma * 0.10)

    def test_noise_every_cell_is_perturbed(self):
        corrupted, info = corruption.inject_noise(self.X_train, 0.05, seed=105)
        self.assertEqual(info["n_cells_noised"], len(self.X_train) * len(config.NUMERIC_FEATURES))
        self.assertTrue((corrupted[config.NUMERIC_FEATURES] != self.X_train[config.NUMERIC_FEATURES].astype(float)).any().any())

    def test_noise_respects_the_non_negative_floor(self):
        corrupted, _ = corruption.inject_noise(self.X_train, 0.20, seed=101)
        for column in config.NUMERIC_FEATURES:
            self.assertGreaterEqual(float(corrupted[column].min()), 0.0)

    def test_combined_corruption_has_both_problems(self):
        corrupted, info = corruption.corrupt(
            self.X_train, "combined", seed=101, missing_rate=0.10, noise_level=0.10
        )
        self.assertGreater(info["n_missing_cells"], 0)
        self.assertGreater(info["n_clipped_at_zero"], 0)
        self.assertGreater(int(corrupted[config.NUMERIC_FEATURES].isna().sum().sum()), 0)

    def test_unknown_mechanism_raises(self):
        with self.assertRaises(ValueError):
            corruption.corrupt(self.X_train, "typhoon", seed=1)

    def test_missing_rate_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            corruption.inject_missing(self.X_train, 1.5, seed=1)


if __name__ == "__main__":
    unittest.main()
