"""Majority-class baseline behaviour and its documented conventions."""

import unittest

import numpy as np

from src import baselines, data_loader


class TestMajorityBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frame = data_loader.load_validated()
        _, _, _, cls.y_test, cls.split = data_loader.get_train_test(frame)
        cls.metrics = baselines.majority_baseline_metrics(cls.y_test)

    def test_accuracy_equals_negative_share(self):
        self.assertAlmostEqual(
            self.metrics["accuracy"], 1 - self.split["test_positive_rate"], places=12
        )

    def test_detects_nothing(self):
        self.assertEqual(self.metrics["true_positives"], 0)
        self.assertEqual(self.metrics["recall"], 0.0)
        self.assertEqual(self.metrics["precision"], 0.0)
        self.assertEqual(self.metrics["f1"], 0.0)
        self.assertEqual(self.metrics["n_predicted_positive"], 0)

    def test_confusion_counts_cover_the_test_set(self):
        total = (
            self.metrics["true_negatives"]
            + self.metrics["false_positives"]
            + self.metrics["false_negatives"]
            + self.metrics["true_positives"]
        )
        self.assertEqual(total, 2_000)
        self.assertEqual(self.metrics["false_negatives"], 68)
        self.assertEqual(self.metrics["true_negatives"], 1_932)

    def test_roc_auc_uses_the_constant_score_convention(self):
        # A constant score cannot rank records. With both classes present,
        # ROC-AUC is 0.5 by the standard convention, not undefined.
        self.assertAlmostEqual(self.metrics["roc_auc"], 0.5)

    def test_average_precision_equals_prevalence_for_constant_scores(self):
        prevalence = self.split["test_positive_rate"]
        self.assertAlmostEqual(self.metrics["average_precision"], prevalence, places=10)


if __name__ == "__main__":
    unittest.main()
