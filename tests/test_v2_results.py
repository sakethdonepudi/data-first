"""V2 artefact consistency, and preservation of the V1 baseline.

These tests read the files produced by `python -m src.run_v2`. They are skipped
if the suite has not been run, so the unit tests stay usable first.
"""

import json
import unittest

import numpy as np
import pandas as pd

from src import config, evaluation

V2_FIGURES = [
    "v2_fig01_accuracy_illusion",
    "v2_fig02_detection_deterioration",
    "v2_fig03_missingness_severity",
    "v2_fig04_noise_severity",
    "v2_fig05_matched_remediation",
    "v2_fig06_split_robustness",
    "v2_fig07_ablation",
    "v2_fig08_pr_roc",
    "v2_fig09_physical_consistency",
]

MISSING = not config.V2_RUNS.exists()


@unittest.skipIf(MISSING, "run `python -m src.run_v2` first")
class TestV2Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.majority = pd.read_csv(config.MAJORITY_BASELINE)
        cls.ablation = pd.read_csv(config.ABLATION_RESULTS)
        cls.ablation_summary = pd.read_csv(config.ABLATION_SUMMARY)
        cls.robustness = pd.read_csv(config.ROBUSTNESS_RESULTS)
        cls.robustness_summary = pd.read_csv(config.ROBUSTNESS_SUMMARY)
        cls.deltas = pd.read_csv(config.ROBUSTNESS_DELTAS)
        cls.physics = pd.read_csv(config.PHYSICAL_DIAGNOSTICS)
        cls.coupled = pd.read_csv(config.COUPLED_NOISE_RESULTS)
        cls.thresholds = pd.read_csv(config.THRESHOLD_RESULTS)
        cls.curves = pd.read_csv(config.THRESHOLD_CURVES)
        cls.stats = pd.read_csv(config.STATISTICS_SUMMARY)
        cls.industrial = pd.read_csv(config.INDUSTRIAL_COUNTS)
        cls.metadata = json.loads(config.V2_METADATA.read_text())

    # --- files and provenance ---------------------------------------------
    def test_all_v2_files_exist(self):
        for path in [
            config.V2_RUNS, config.MAJORITY_BASELINE, config.ROBUSTNESS_RESULTS,
            config.ABLATION_RESULTS, config.PHYSICAL_DIAGNOSTICS,
            config.COUPLED_NOISE_RESULTS, config.THRESHOLD_RESULTS,
            config.STATISTICS_SUMMARY, config.INDUSTRIAL_COUNTS,
        ]:
            self.assertTrue(path.exists(), path)
            self.assertGreater(path.stat().st_size, 0, path)

    def test_metadata_records_the_run(self):
        self.assertEqual(self.metadata["version"], "V2")
        self.assertFalse(self.metadata["smoke_run"])
        self.assertEqual(self.metadata["dataset"]["sha256"], config.RAW_SHA256)
        self.assertEqual(self.metadata["settings"]["split_seeds"], config.SPLIT_SEEDS_V2)
        self.assertEqual(len(self.metadata["source_commit"]), 40)
        self.assertEqual(self.metadata["environment"]["python"], "3.11.9")

    # --- V1 preservation ---------------------------------------------------
    def test_v1_artefacts_are_unchanged(self):
        v1 = pd.read_csv(config.EXPERIMENT_RESULTS)
        self.assertEqual(len(v1), 72)
        reference = v1[v1["condition"] == "A"].iloc[0]
        self.assertAlmostEqual(float(reference["f1"]), 0.6139, places=4)
        paired = pd.read_csv(config.PAIRED_DIFFERENCES)
        self.assertEqual(len(paired), 35)
        summary = pd.read_csv(config.SUMMARY_METRICS)
        self.assertEqual(len(summary), 16)

    def test_v2_does_not_write_into_v1(self):
        self.assertIn("v1", str(config.EXPERIMENT_RESULTS))
        self.assertIn("v2", str(config.V2_RUNS))

    # --- majority baseline -------------------------------------------------
    def test_majority_baseline(self):
        self.assertEqual(len(self.majority), 1)
        row = self.majority.iloc[0]
        self.assertEqual(int(row["false_negatives"]), 68)
        self.assertEqual(float(row["recall"]), 0.0)
        self.assertAlmostEqual(float(row["accuracy"]), 1 - 68 / 2000, places=12)
        self.assertAlmostEqual(float(row["roc_auc"]), 0.5)

    # --- ablation ----------------------------------------------------------
    def test_ablation_is_matched_and_complete(self):
        self.assertEqual(set(self.ablation["arm"]), {"none", "impute", "clip", "both"})
        counts = self.ablation.groupby("condition")["corruption_seed"].nunique()
        self.assertEqual(int(counts["clean"]), 1)
        for condition in ["missing_20", "noise_20", "combined_10"]:
            self.assertEqual(int(counts[condition]), len(config.V2_CORRUPTION_SEEDS))

        for _, group in self.ablation.groupby("pair_id"):
            self.assertEqual(len(group), 4, "every pair must have all four arms")
            self.assertEqual(group["n_train_rows"].nunique(), 1)
            self.assertEqual(group["n_missing_cells"].nunique(), 1)

    def test_ablation_summary_shape(self):
        self.assertEqual(len(self.ablation_summary), 4 * 4)

    def test_ablation_clean_control_matches_v1_reference(self):
        row = self.ablation[
            (self.ablation["condition"] == "clean") & (self.ablation["arm"] == "none")
        ].iloc[0]
        self.assertAlmostEqual(float(row["f1"]), 0.6139, places=4)

    # --- robustness --------------------------------------------------------
    def test_five_splits_are_present(self):
        self.assertEqual(sorted(self.robustness["split_seed"].unique()), config.SPLIT_SEEDS_V2)
        self.assertEqual(self.robustness["split_test_rows"].nunique(), 1)
        self.assertEqual(int(self.robustness["split_test_rows"].iloc[0]), 2000)

    def test_robustness_matched_within_split(self):
        for split, group in self.robustness.groupby("split_seed"):
            self.assertEqual(len(group), 1 + 1 + 2 * 4)
            self.assertEqual(group["hyperparameters"].nunique(), 1)
            self.assertEqual(group["split_test_positives"].nunique(), 1)

    def test_deltas_one_row_per_split_and_comparison(self):
        self.assertEqual(len(self.deltas), 5 * 3)
        self.assertEqual(self.deltas["comparison"].nunique(), 3)

    def test_robustness_summary_reports_range(self):
        for metric in ["f1", "recall"]:
            self.assertTrue(
                (self.robustness_summary[f"min_{metric}"] <= self.robustness_summary[f"max_{metric}"]).all()
            )

    # --- physical consistency ---------------------------------------------
    def test_coupled_noise_preserves_invariants(self):
        clean = self.physics[self.physics["label"] == "clean"].iloc[0]
        coupled = self.physics[self.physics["label"] == "coupled noise 20%"].iloc[0]
        self.assertAlmostEqual(coupled["gap_sd"], clean["gap_sd"], places=6)
        self.assertAlmostEqual(
            coupled["power_share_outside_band"], clean["power_share_outside_band"], places=12
        )

    def test_independent_noise_breaks_invariants(self):
        clean = self.physics[self.physics["label"] == "clean"].iloc[0]
        independent = self.physics[self.physics["label"] == "independent noise 20%"].iloc[0]
        self.assertGreater(independent["gap_sd"], clean["gap_sd"])
        self.assertGreater(independent["power_share_outside_band"], clean["power_share_outside_band"])

    def test_coupled_model_differs_from_independent(self):
        self.assertEqual(len(self.coupled), 10)
        coupled = self.coupled[self.coupled["mechanism"] == "coupled"]
        independent = self.coupled[self.coupled["mechanism"] == "independent"]
        self.assertLess(float(coupled["max_abs_power_change_w"].max()), 1e-6)
        self.assertGreater(float(independent["max_abs_power_change_w"].max()), 1000)
        self.assertNotAlmostEqual(
            float(coupled["f1"].mean()), float(independent["f1"].mean()), places=6
        )

    # --- thresholds --------------------------------------------------------
    def test_threshold_selection_is_in_range_and_uses_all_conditions(self):
        self.assertGreater(len(self.thresholds), 0)
        self.assertTrue(((self.thresholds["selected_threshold"] > 0) & (self.thresholds["selected_threshold"] < 1)).all())
        self.assertEqual(self.thresholds["condition_id"].nunique(), 5)

    def test_threshold_deltas_are_consistent(self):
        np.testing.assert_allclose(
            self.thresholds["delta_f1"],
            self.thresholds["selected_f1"] - self.thresholds["default_f1"],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            self.thresholds["delta_recall"],
            self.thresholds["selected_recall"] - self.thresholds["default_recall"],
            atol=1e-12,
        )

    def test_reference_threshold_run_matches_v1(self):
        row = self.thresholds[self.thresholds["condition_id"] == "A"].iloc[0]
        self.assertAlmostEqual(float(row["default_f1"]), 0.6139, places=4)

    def test_curves_exist_for_each_condition(self):
        self.assertEqual(set(self.curves["condition_id"]), {"A", "M_B", "M_C", "N_B", "N_C"})
        self.assertEqual(set(self.curves["curve"]), {"roc", "pr"})

    # --- statistics and practical counts -----------------------------------
    def test_statistics_cover_each_analysis(self):
        self.assertEqual(
            set(self.stats["analysis"]),
            {"v1_matched_remediation", "v2_ablation", "v2_split_robustness", "v2_threshold"},
        )
        robustness_rows = self.stats[self.stats["analysis"] == "v2_split_robustness"]
        self.assertEqual(int(robustness_rows["n_units"].iloc[0]), 5)
        self.assertTrue((robustness_rows["bootstrap_low"] <= robustness_rows["bootstrap_high"]).all())

    def test_industrial_counts_are_a_single_identified_run(self):
        self.assertEqual(len(self.industrial), 7)
        self.assertEqual(int(self.industrial["corruption_seed"].min()), 0)
        self.assertEqual(int(self.industrial["corruption_seed"].max()), 101)
        np.testing.assert_array_equal(
            self.industrial["detected_failures"] + self.industrial["missed_failures"],
            self.industrial["test_failures"],
        )
        self.assertTrue((self.industrial["cost_note"].str.contains("illustrative").all()))

    # --- figures -----------------------------------------------------------
    def test_all_v2_figures_exist(self):
        for name in V2_FIGURES:
            for suffix in (".png", ".svg"):
                path = config.V2_FIGURES / f"{name}{suffix}"
                self.assertTrue(path.exists(), path)
                self.assertGreater(path.stat().st_size, 5_000, path)

    def test_v2_runs_concatenates_the_experiments(self):
        self.assertEqual(len(self.ablation) + len(self.robustness), len(pd.read_csv(config.V2_RUNS)))


if __name__ == "__main__":
    unittest.main()
