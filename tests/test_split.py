"""The train/test split must be created once and reused exactly."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src import config, data_loader


class TestSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = data_loader.load_validated()
        _, cls.y = data_loader.make_features(cls.frame)

    def test_split_is_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "split.npz"
            train1, test1 = data_loader.create_split(self.y, path=path)
            path.unlink()  # force a fresh computation with the same settings
            train2, test2 = data_loader.create_split(self.y, path=path)
        np.testing.assert_array_equal(train1, train2)
        np.testing.assert_array_equal(test1, test2)

    def test_split_file_reproduces_the_same_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "split.npz"
            train_a, test_a = data_loader.create_split(self.y, path=path)
            train_b, test_b = data_loader.create_split(self.y, path=path)
        np.testing.assert_array_equal(train_a, train_b)
        np.testing.assert_array_equal(test_a, test_b)

    def test_split_sizes(self):
        train, test = data_loader.create_split(self.y)
        self.assertEqual(len(train), 8_000)
        self.assertEqual(len(test), 2_000)
        self.assertAlmostEqual(len(test) / len(self.y), config.TEST_SIZE, places=6)

    def test_sets_are_disjoint_and_complete(self):
        train, test = data_loader.create_split(self.y)
        self.assertEqual(len(np.intersect1d(train, test)), 0)
        np.testing.assert_array_equal(np.sort(np.concatenate([train, test])), np.arange(len(self.y)))

    def test_split_is_stratified(self):
        train, test = data_loader.create_split(self.y)
        overall = self.y.mean()
        for subset in (train, test):
            self.assertAlmostEqual(self.y.iloc[subset].mean(), overall, delta=0.005)

    def test_feature_and_label_indices_stay_aligned(self):
        X_train, X_test, y_train, y_test, summary = data_loader.get_train_test(self.frame)
        train, test = data_loader.create_split(self.y)
        expected = self.frame.loc[train, "Air temperature [K]"].to_numpy()
        np.testing.assert_allclose(X_train["Air temperature [K]"].to_numpy(), expected)
        np.testing.assert_array_equal(
            y_train.to_numpy(), self.frame.loc[train, config.TARGET].to_numpy()
        )
        self.assertEqual(len(X_train), summary["n_train"])
        self.assertEqual(len(X_test), summary["n_test"])


if __name__ == "__main__":
    unittest.main()
