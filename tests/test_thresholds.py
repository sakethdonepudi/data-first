"""Threshold selection must use training data only, and behave predictably."""

import inspect
import unittest

import numpy as np

from src import data_loader, evaluation, preprocessing, thresholds


class TestThresholdSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frame = data_loader.load_validated()
        X_train, X_test, y_train, y_test, _ = data_loader.get_train_test(frame)
        # A subset keeps the test fast; the procedure is unchanged.
        cls.X_train = X_train.iloc[:1_500].reset_index(drop=True)
        cls.y_train = y_train.iloc[:1_500].reset_index(drop=True)
        cls.X_test = X_test
        cls.y_test = y_test
        cls.levels = preprocessing.fit_category_levels(cls.X_train)

    def test_selection_has_no_test_set_argument(self):
        parameters = set(inspect.signature(thresholds.select_threshold_cv).parameters)
        self.assertNotIn("y_test", parameters)
        self.assertNotIn("X_test", parameters)

    def test_threshold_is_a_probability(self):
        selected = thresholds.select_threshold_cv(
            self.X_train, self.y_train, self.levels, arm="none", folds=3
        )
        self.assertGreater(selected["threshold"], 0.0)
        self.assertLess(selected["threshold"], 1.0)
        self.assertGreaterEqual(selected["oof_f1_at_threshold"], 0.0)
        self.assertLessEqual(selected["oof_f1_at_threshold"], 1.0)

    def test_selection_is_reproducible(self):
        first = thresholds.select_threshold_cv(
            self.X_train, self.y_train, self.levels, folds=3
        )
        second = thresholds.select_threshold_cv(
            self.X_train, self.y_train, self.levels, folds=3
        )
        self.assertEqual(first["threshold"], second["threshold"])

    def test_threshold_changes_labels_not_scores(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, size=200)
        scores = rng.random(200)
        low = evaluation.evaluate_predictions(y, scores, threshold=0.3)
        high = evaluation.evaluate_predictions(y, scores, threshold=0.7)
        self.assertGreaterEqual(low["n_predicted_positive"], high["n_predicted_positive"])
        self.assertGreaterEqual(low["recall"], high["recall"])


if __name__ == "__main__":
    unittest.main()
