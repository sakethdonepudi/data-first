"""Descriptive statistics for paired differences."""

import unittest

import numpy as np

from src import statistics


class TestStatistics(unittest.TestCase):
    def test_counts_and_spread(self):
        values = [0.1, -0.2, 0.0, 0.4, -0.1]
        row = statistics.summarise_differences(values, "demo")
        self.assertEqual(row["n"], 5)
        self.assertEqual(row["n_positive"], 2)
        self.assertEqual(row["n_negative"], 2)
        self.assertEqual(row["n_zero"], 1)
        self.assertAlmostEqual(row["mean"], 0.04)
        self.assertAlmostEqual(row["median"], 0.0)
        self.assertAlmostEqual(row["min"], -0.2)
        self.assertAlmostEqual(row["max"], 0.4)

    def test_nan_values_are_dropped_not_counted_as_zero(self):
        row = statistics.summarise_differences([0.2, float("nan"), -0.2])
        self.assertEqual(row["n"], 2)
        self.assertEqual(row["n_positive"], 1)
        self.assertEqual(row["n_negative"], 1)
        self.assertEqual(row["n_zero"], 0)

    def test_bootstrap_interval_is_reproducible(self):
        values = [0.02, 0.05, -0.01, 0.03, 0.04]
        first = statistics.bootstrap_mean_interval(values, n_resamples=500, seed=7)
        second = statistics.bootstrap_mean_interval(values, n_resamples=500, seed=7)
        self.assertEqual(first, second)

    def test_bootstrap_interval_brackets_the_mean(self):
        values = np.array([0.02, 0.05, -0.01, 0.03, 0.04])
        low, high = statistics.bootstrap_mean_interval(values, n_resamples=2000, seed=42)
        self.assertLessEqual(low, values.mean())
        self.assertGreaterEqual(high, values.mean())

    def test_too_few_units_gives_nan_interval(self):
        low, high = statistics.bootstrap_mean_interval([0.1])
        self.assertTrue(np.isnan(low))
        self.assertTrue(np.isnan(high))

    def test_summary_row_contains_interval_and_n(self):
        row = statistics.summarise_with_interval([0.01, 0.02, 0.03], "three")
        for column in ["bootstrap_low", "bootstrap_high", "bootstrap_confidence", "n"]:
            self.assertIn(column, row)
        self.assertEqual(row["n"], 3)
        self.assertEqual(row["bootstrap_confidence"], 0.95)


if __name__ == "__main__":
    unittest.main()
