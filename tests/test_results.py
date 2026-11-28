"""The generated result files must exist, be complete and be internally consistent.

These tests read the artefacts produced by `python -m src.run_experiments`.
They are skipped (not failed) if the suite has not been run yet, so the unit
tests stay usable before the expensive run.
"""

import json
import unittest

import numpy as np
import pandas as pd

from src import config, data_loader, evaluation

EXPECTED_FIGURES = [
    "fig01_class_distribution",
    "fig02_feature_distributions",
    "fig03_correlation_heatmap",
    "fig04_features_by_failure",
    "fig05_reference_confusion_matrix",
    "fig06_condition_comparison",
    "fig07_missingness",
    "fig08_noise",
    "fig09_repetition_variability",
    "fig10_recovery",
    "fig11_clipping_diagnostic",
]

MISSING_RESULTS = not config.EXPERIMENT_RESULTS.exists()


@unittest.skipIf(MISSING_RESULTS, "run `python -m src.run_experiments` first")
class TestResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = pd.read_csv(config.EXPERIMENT_RESULTS)
        cls.summary = pd.read_csv(config.SUMMARY_METRICS)
        cls.paired = pd.read_csv(config.PAIRED_DIFFERENCES)
        cls.metadata = json.loads(config.RUN_METADATA.read_text())

    def test_all_result_files_exist(self):
        for path in (
            config.EXPERIMENT_RESULTS,
            config.SUMMARY_METRICS,
            config.PAIRED_DIFFERENCES,
            config.RUN_METADATA,
            config.REFERENCE_PREDICTIONS,
        ):
            self.assertTrue(path.exists(), path)
            self.assertGreater(path.stat().st_size, 0, path)

    def test_expected_columns(self):
        for column in ["run_id", "condition", "mechanism", "corruption_seed", "strategy"]:
            self.assertIn(column, self.runs.columns)
        for metric in evaluation.METRIC_COLUMNS:
            self.assertIn(metric, self.runs.columns)

    def test_reference_run_is_present_once(self):
        reference = self.runs[self.runs["condition"] == "A"]
        self.assertEqual(len(reference), 1)
        self.assertEqual(int(reference.iloc[0]["n_train_rows"]), 8_000)

    def test_every_condition_has_all_repetitions(self):
        counts = (
            self.runs[self.runs["condition"].isin(["B", "C"])]
            .groupby(["mechanism", "missing_rate", "noise_level", "condition"], dropna=False)
            .size()
        )
        self.assertTrue((counts == 5).all(), counts[counts != 5])

    def test_corrupted_and_remediated_pairs_match(self):
        b_ids = set(self.runs.loc[self.runs["condition"] == "B", "pair_id"])
        c_ids = set(self.runs.loc[self.runs["condition"] == "C", "pair_id"])
        self.assertEqual(b_ids, c_ids)
        self.assertEqual(len(b_ids), len(self.paired))

    def test_all_runs_share_training_size_and_features(self):
        self.assertEqual(self.runs["n_train_rows"].nunique(), 1)
        self.assertEqual(self.runs["n_train_features"].nunique(), 1)
        self.assertEqual(self.runs["threshold"].nunique(), 1)

    def test_hyperparameters_are_identical_across_runs(self):
        self.assertEqual(self.runs["hyperparameters"].nunique(), 1)
        self.assertEqual(self.runs["model_seed"].nunique(), 1)

    def test_metrics_are_valid(self):
        for metric in evaluation.METRIC_COLUMNS:
            values = self.runs[metric]
            self.assertFalse(values.isna().any(), metric)
            self.assertTrue(((values >= 0) & (values <= 1)).all(), metric)

    def test_confusion_counts_reproduce_accuracy(self):
        reconstructed = (
            self.runs["true_negatives"] + self.runs["true_positives"]
        ) / (
            self.runs["true_negatives"]
            + self.runs["true_positives"]
            + self.runs["false_negatives"]
            + self.runs["false_positives"]
        )
        np.testing.assert_allclose(reconstructed, self.runs["accuracy"], atol=1e-12)

    def test_corruption_rates_are_as_requested(self):
        missing = self.runs[(self.runs["mechanism"] == "missing") & (self.runs["condition"] == "B")]
        self.assertEqual(sorted(missing["missing_rate"].unique()), config.MISSING_RATES)
        noise = self.runs[(self.runs["mechanism"] == "noise") & (self.runs["condition"] == "B")]
        self.assertEqual(sorted(noise["noise_level"].unique()), config.NOISE_LEVELS)

    def test_missing_cells_match_the_requested_rate(self):
        missing = self.runs[(self.runs["mechanism"] == "missing") & (self.runs["condition"] == "B")]
        expected = np.round(missing["missing_rate"] * missing["n_train_rows"] * 5).astype(int)
        np.testing.assert_array_equal(missing["n_missing_cells"].to_numpy(), expected.to_numpy())

    def test_remediation_records_its_own_work(self):
        # In condition C the imputed cell count must equal the cells removed.
        c_rows = self.runs[
            (self.runs["condition"] == "C") & (self.runs["mechanism"].isin(["missing", "combined"]))
        ]
        np.testing.assert_array_equal(
            c_rows["n_missing_cells_imputed"].to_numpy(), c_rows["n_missing_cells"].to_numpy()
        )

    def test_clipping_diagnostic_is_recorded(self):
        diagnostic = self.runs[self.runs["condition"] == "A_clip"]
        self.assertEqual(len(diagnostic), 1)
        self.assertGreater(int(diagnostic.iloc[0]["n_values_clipped"]), 0)

    def test_summary_covers_every_condition(self):
        for condition in ["A", "A_clip", "B", "C"]:
            self.assertIn(condition, set(self.summary["condition"]))
        groups = ["condition", "mechanism", "missing_rate", "noise_level"]
        self.assertEqual(len(self.summary), self.runs.groupby(groups, dropna=False).ngroups)
        self.assertEqual(int(self.summary["n_runs"].sum()), len(self.runs))

    def test_paired_differences_are_consistent(self):
        merged = self.paired.merge(
            self.runs[self.runs["condition"] == "B"][["pair_id", "f1"]], on="pair_id"
        ).merge(
            self.runs[self.runs["condition"] == "C"][["pair_id", "f1"]],
            on="pair_id",
            suffixes=("_b", "_c"),
        )
        np.testing.assert_allclose(
            merged["delta_f1"], merged["f1_c"] - merged["f1_b"], atol=1e-12
        )

    def test_metadata_matches_the_actual_dataset(self):
        self.assertEqual(self.metadata["dataset"]["sha256"], config.RAW_SHA256)
        self.assertEqual(self.metadata["dataset"]["rows"], 10_000)
        self.assertEqual(self.metadata["split"]["n_train"], 8_000)
        self.assertEqual(self.metadata["split"]["n_test"], 2_000)
        self.assertFalse(self.metadata["smoke_run"])
        self.assertEqual(
            self.metadata["features"]["excluded"], config.DROP_COLUMNS
        )

    def test_all_figures_were_generated(self):
        for name in EXPECTED_FIGURES:
            for suffix in (".png", ".svg"):
                path = config.FIGURES / f"{name}{suffix}"
                self.assertTrue(path.exists(), path)
                self.assertGreater(path.stat().st_size, 5_000, path)

    def test_reference_predictions_cover_the_test_set(self):
        predictions = pd.read_csv(config.REFERENCE_PREDICTIONS)
        self.assertEqual(len(predictions), 2_000)
        self.assertEqual(int(predictions["y_true"].sum()), 68)
        self.assertTrue(set(predictions["y_pred"].unique()) <= {0, 1})


if __name__ == "__main__":
    unittest.main()
