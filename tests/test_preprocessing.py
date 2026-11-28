"""Preprocessing must learn from training data only, and be applied the same way twice."""

import unittest

import numpy as np
import pandas as pd

from src import config, corruption, data_loader, preprocessing


class TestPreprocessing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frame = data_loader.load_validated()
        cls.X_train, cls.X_test, cls.y_train, cls.y_test, _ = data_loader.get_train_test(frame)
        cls.corrupted, _ = corruption.inject_missing(cls.X_train, 0.20, seed=101)

    def test_pipeline_removes_all_missing_values(self):
        pipeline = preprocessing.CleaningPipeline()
        cleaned = pipeline.fit_transform(self.corrupted)
        self.assertEqual(int(cleaned[config.NUMERIC_FEATURES].isna().sum().sum()), 0)

    def test_imputed_values_equal_training_medians(self):
        pipeline = preprocessing.CleaningPipeline().fit(self.corrupted)
        cleaned = pipeline.transform(self.corrupted)
        for column in config.NUMERIC_FEATURES:
            expected = self.corrupted[column].median()
            self.assertAlmostEqual(pipeline.medians_[column], expected)
            # Values at the imputed positions must equal the learned median,
            # unless clipping later moved the median outside the bounds.
            imputed_positions = self.corrupted[column].isna()
            values = cleaned.loc[imputed_positions, column]
            if len(values):
                self.assertTrue(np.allclose(values, expected))

    def test_bounds_are_the_training_quartiles(self):
        pipeline = preprocessing.CleaningPipeline().fit(self.corrupted)
        for column in config.NUMERIC_FEATURES:
            q1 = self.corrupted[column].quantile(0.25)
            q3 = self.corrupted[column].quantile(0.75)
            iqr = q3 - q1
            self.assertAlmostEqual(pipeline.lower_[column], q1 - config.IQR_K * iqr)
            self.assertAlmostEqual(pipeline.upper_[column], q3 + config.IQR_K * iqr)

    def test_transform_does_not_learn_from_test_data(self):
        """Fitting on train and transforming test must use the train parameters."""
        pipeline = preprocessing.CleaningPipeline().fit(self.corrupted)
        bounds_before = pipeline.lower_.copy()

        transformed_test = pipeline.transform(self.X_test)

        pd.testing.assert_series_equal(pipeline.lower_, bounds_before)
        for column in config.NUMERIC_FEATURES:
            self.assertGreaterEqual(float(transformed_test[column].min()), pipeline.lower_[column])
            self.assertLessEqual(float(transformed_test[column].max()), pipeline.upper_[column])

    def test_fit_on_corrupted_data_is_not_fit_on_clean_data(self):
        """Evidence that original values are not used to restore corrupted ones."""
        pipeline_corrupted = preprocessing.CleaningPipeline().fit(self.corrupted)
        pipeline_clean = preprocessing.CleaningPipeline().fit(self.X_train)
        self.assertFalse(pipeline_corrupted.medians_.equals(pipeline_clean.medians_))

    def test_output_row_count_is_preserved(self):
        cleaned = preprocessing.CleaningPipeline().fit_transform(self.corrupted)
        self.assertEqual(len(cleaned), len(self.corrupted))

    def test_clipping_never_adds_values_and_never_drops_rows(self):
        pipeline = preprocessing.CleaningPipeline().fit(self.corrupted)
        report = {}
        cleaned = pipeline.transform(self.corrupted, report=report)
        self.assertGreaterEqual(report["n_values_clipped"], 0)
        self.assertEqual(report["n_missing_imputed"], int(self.corrupted[config.NUMERIC_FEATURES].isna().sum().sum()))
        self.assertEqual(len(cleaned), len(self.corrupted))

    def test_categorical_encoding_is_structural_and_consistent(self):
        levels = preprocessing.fit_category_levels(self.X_train)
        self.assertEqual(levels, ["H", "L", "M"])

        encoded_train = preprocessing.encode_categorical(self.corrupted, levels)
        encoded_test = preprocessing.encode_categorical(self.X_test, levels)

        self.assertEqual(list(encoded_train.columns), preprocessing.design_matrix_columns(levels))
        self.assertEqual(list(encoded_train.columns), list(encoded_test.columns))
        # One-hot rows sum to exactly one.
        type_columns = [c for c in encoded_train.columns if c.startswith("Type_")]
        self.assertTrue((encoded_train[type_columns].sum(axis=1) == 1).all())

    def test_unknown_category_encodes_as_all_zero(self):
        levels = ["H", "L", "M"]
        odd = self.X_test.head(2).copy()
        odd[config.CATEGORICAL_FEATURES[0]] = "X"
        encoded = preprocessing.encode_categorical(odd, levels)
        type_columns = [c for c in encoded.columns if c.startswith("Type_")]
        self.assertTrue((encoded[type_columns].sum(axis=1) == 0).all())

    def test_imputation_can_be_disabled(self):
        pipeline = preprocessing.CleaningPipeline(impute=False, clip=False)
        out = pipeline.fit_transform(self.corrupted)
        self.assertEqual(
            int(out[config.NUMERIC_FEATURES].isna().sum().sum()),
            int(self.corrupted[config.NUMERIC_FEATURES].isna().sum().sum()),
        )

    def test_clipping_can_be_disabled_without_imputation(self):
        pipeline = preprocessing.CleaningPipeline(impute=False, clip=True)
        report = {}
        out = pipeline.fit(self.corrupted).transform(self.corrupted, report=report)
        # NaN stays, but extreme observed values are capped.
        self.assertGreater(int(out[config.NUMERIC_FEATURES].isna().sum().sum()), 0)
        self.assertGreater(report["n_values_clipped"], 0)

    def test_nan_survives_encoding_for_experiment_b(self):
        encoded = preprocessing.encode_categorical(self.corrupted, ["H", "L", "M"])
        self.assertGreater(int(encoded.isna().sum().sum()), 0)


if __name__ == "__main__":
    unittest.main()
