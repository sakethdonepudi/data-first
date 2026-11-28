"""Ablation arms: what each preprocessing step actually changes."""

import unittest

import numpy as np
import pandas as pd

from src import ablation, config, corruption, data_loader, preprocessing


class TestAblationArms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frame = data_loader.load_validated()
        cls.X_train, cls.X_test, cls.y_train, cls.y_test, _ = data_loader.get_train_test(frame)
        cls.corrupted, _ = corruption.inject_missing(
            cls.X_train, config.SEVERE_MISSING_RATE, seed=101
        )

    def test_arm_definitions_are_complete(self):
        self.assertEqual(set(ablation.ARMS), {"none", "impute", "clip", "both"})
        self.assertFalse(ablation.ARMS["none"]["impute"])
        self.assertFalse(ablation.ARMS["none"]["clip"])
        self.assertTrue(ablation.ARMS["both"]["impute"])
        self.assertTrue(ablation.ARMS["both"]["clip"])

    def test_none_arm_is_the_identity(self):
        prepared, report = ablation.apply_arm("none", self.corrupted)
        pd.testing.assert_frame_equal(prepared, self.corrupted)
        self.assertEqual(report["n_missing_imputed"], 0)
        self.assertEqual(report["n_values_clipped"], 0)

    def test_impute_arm_fills_without_clipping(self):
        prepared, report = ablation.apply_arm("impute", self.corrupted)
        self.assertEqual(int(prepared[config.NUMERIC_FEATURES].isna().sum().sum()), 0)
        self.assertEqual(report["n_values_clipped"], 0)
        self.assertGreater(report["n_missing_imputed"], 0)

    def test_clip_arm_keeps_missing_values(self):
        prepared, report = ablation.apply_arm("clip", self.corrupted)
        missing_before = int(self.corrupted[config.NUMERIC_FEATURES].isna().sum().sum())
        missing_after = int(prepared[config.NUMERIC_FEATURES].isna().sum().sum())
        self.assertEqual(missing_after, missing_before)
        self.assertEqual(report["n_missing_imputed"], 0)

    def test_clip_arm_applies_the_iqr_fence_to_the_same_rows(self):
        prepared, _ = ablation.apply_arm("clip", self.corrupted)
        clean = self.corrupted[config.NUMERIC_FEATURES].astype(float)
        q1 = clean.quantile(0.25)
        q3 = clean.quantile(0.75)
        iqr = q3 - q1
        expected = clean.clip(lower=q1 - config.IQR_K * iqr, upper=q3 + config.IQR_K * iqr, axis=1)
        pd.testing.assert_frame_equal(prepared[config.NUMERIC_FEATURES], expected)

    def test_unknown_arm_raises(self):
        with self.assertRaises(ValueError):
            ablation.apply_arm("magic", self.X_train)

    def test_matched_deltas_use_the_same_pair(self):
        runs = pd.DataFrame(
            [
                {"pair_id": "a", "condition": "c", "arm": "none", "corruption_seed": 1, "f1": 0.4},
                {"pair_id": "a", "condition": "c", "arm": "impute", "corruption_seed": 1, "f1": 0.5},
                {"pair_id": "b", "condition": "c", "arm": "none", "corruption_seed": 2, "f1": 0.2},
                {"pair_id": "b", "condition": "c", "arm": "impute", "corruption_seed": 2, "f1": 0.1},
            ]
        )
        deltas = ablation.matched_deltas(runs)
        impute = deltas[deltas["arm"] == "impute"].set_index("pair_id")["delta_f1"]
        self.assertAlmostEqual(impute["a"], 0.1)
        self.assertAlmostEqual(impute["b"], -0.1)


if __name__ == "__main__":
    unittest.main()
