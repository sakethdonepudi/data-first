"""Dataset acquisition, schema and leakage guards."""

import unittest

import pandas as pd

from src import config, data_loader


class TestDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = data_loader.load_validated()

    def test_file_exists_and_checksum_matches(self):
        self.assertTrue(config.RAW_DATA_FILE.exists())
        self.assertEqual(data_loader.sha256_of(config.RAW_DATA_FILE), config.RAW_SHA256)

    def test_schema_is_valid(self):
        self.assertEqual(data_loader.validate_schema(self.frame), [])

    def test_shape_and_columns(self):
        self.assertEqual(self.frame.shape, (10_000, 14))
        self.assertEqual(list(self.frame.columns), data_loader.EXPECTED_COLUMNS)

    def test_no_missing_values_in_raw_data(self):
        self.assertEqual(int(self.frame.isna().sum().sum()), 0)

    def test_no_duplicate_rows(self):
        self.assertEqual(int(self.frame.duplicated().sum()), 0)
        # Also no duplicate measurements, even ignoring the identifiers.
        feature_rows = self.frame.drop(columns=["UDI", "Product ID"])
        self.assertEqual(int(feature_rows.duplicated().sum()), 0)

    def test_target_is_binary_and_imbalanced(self):
        values = set(self.frame[config.TARGET].unique())
        self.assertEqual(values, {0, 1})
        rate = self.frame[config.TARGET].mean()
        self.assertLess(rate, 0.10, "class imbalance is a core feature of this dataset")
        self.assertEqual(int(self.frame[config.TARGET].sum()), 339)

    def test_failure_mode_flags_do_not_perfectly_reconstruct_target(self):
        """Recorded so that 'the OR equals the target' is never assumed silently."""
        combined = self.frame[config.FAILURE_MODE_COLUMNS].max(axis=1)
        mismatches = int((combined != self.frame[config.TARGET]).sum())
        self.assertEqual(mismatches, 27)

    def test_leakage_columns_are_not_in_features(self):
        X, _ = data_loader.make_features(self.frame)
        for column in config.DROP_COLUMNS:
            self.assertNotIn(column, X.columns, f"{column} must never be a model input")

    def test_target_is_not_in_features(self):
        X, y = data_loader.make_features(self.frame)
        self.assertNotIn(config.TARGET, X.columns)
        self.assertEqual(len(y), len(X))

    def test_identifiers_and_failure_modes_are_excluded(self):
        X, _ = data_loader.make_features(self.frame)
        self.assertEqual(
            list(X.columns), config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES
        )


if __name__ == "__main__":
    unittest.main()
