"""Model configuration and metric definitions."""

import unittest

import numpy as np

from src import config, evaluation


class TestModelAndMetrics(unittest.TestCase):
    def test_model_uses_the_frozen_configuration(self):
        model = evaluation.build_model()
        self.assertEqual(model.n_estimators, config.RF_PARAMS["n_estimators"])
        self.assertEqual(model.class_weight, config.RF_PARAMS["class_weight"])
        self.assertEqual(model.random_state, config.RANDOM_STATE)
        self.assertEqual(model.get_params()["n_jobs"], -1)

    def test_perfect_predictions_score_one(self):
        y = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        metrics = evaluation.evaluate_predictions(y, scores)
        self.assertAlmostEqual(metrics["f1"], 1.0)
        self.assertAlmostEqual(metrics["recall"], 1.0)
        self.assertAlmostEqual(metrics["roc_auc"], 1.0)
        self.assertEqual(metrics["false_negatives"], 0)

    def test_all_negative_predictions_catch_nothing(self):
        y = np.array([0, 0, 0, 1])
        scores = np.array([0.1, 0.2, 0.3, 0.4])
        metrics = evaluation.evaluate_predictions(y, scores)
        self.assertEqual(metrics["recall"], 0.0)
        self.assertEqual(metrics["true_positives"], 0)
        self.assertEqual(metrics["false_negatives"], 1)
        # Accuracy is high even though the failure was missed: the point of the
        # imbalance discussion.
        self.assertGreater(metrics["accuracy"], 0.7)

    def test_confusion_matrix_counts_add_up(self):
        rng = np.random.default_rng(0)
        y = (rng.random(500) < 0.3).astype(int)
        scores = rng.random(500)
        metrics = evaluation.evaluate_predictions(y, scores)
        total = (
            metrics["true_negatives"]
            + metrics["false_positives"]
            + metrics["false_negatives"]
            + metrics["true_positives"]
        )
        self.assertEqual(total, 500)
        self.assertEqual(total, metrics["n_test"])

    def test_metrics_are_in_range(self):
        rng = np.random.default_rng(1)
        y = (rng.random(400) < 0.1).astype(int)
        scores = rng.random(400)
        metrics = evaluation.evaluate_predictions(y, scores)
        for name in evaluation.METRIC_COLUMNS:
            self.assertGreaterEqual(metrics[name], 0.0, name)
            self.assertLessEqual(metrics[name], 1.0, name)

    def test_threshold_is_applied_consistently(self):
        y = np.array([0, 1])
        metrics = evaluation.evaluate_predictions(y, np.array([0.49, 0.51]), threshold=0.5)
        self.assertEqual(metrics["n_predicted_positive"], 1)

    def test_recovery_ratio_is_undefined_without_a_loss(self):
        # Reference equals corrupted: nothing was lost, so recovery is NaN.
        self.assertTrue(np.isnan(evaluation.recovery_ratio(0.5, 0.5, 0.5)))
        self.assertTrue(np.isnan(evaluation.recovery_ratio(0.6, 0.5, 0.5)))

    def test_recovery_ratio_is_bounded_when_loss_is_known(self):
        # Lost 0.2, recovered 0.1 -> half the loss.
        self.assertAlmostEqual(evaluation.recovery_ratio(0.4, 0.3, 0.5), 0.5)


if __name__ == "__main__":
    unittest.main()
