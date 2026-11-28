"""Coupled noise must preserve the two relationships it claims to preserve."""

import unittest

import numpy as np

from src import config, corruption, data_loader, physics


class TestCoupledNoise(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frame = data_loader.load_validated()
        cls.X_train = data_loader.get_train_test(frame)[0]

    def test_temperature_gap_is_unchanged(self):
        for level in config.NOISE_LEVELS:
            coupled, _ = corruption.inject_coupled_noise(self.X_train, level, seed=101)
            before = physics.temperature_gap(self.X_train)
            after = physics.temperature_gap(coupled)
            self.assertLess(float((after - before).abs().max()), 1e-9, level)

    def test_power_is_unchanged(self):
        for level in config.NOISE_LEVELS:
            coupled, _ = corruption.inject_coupled_noise(self.X_train, level, seed=101)
            before = physics.power_watts(self.X_train).to_numpy()
            after = physics.power_watts(coupled).to_numpy()
            self.assertTrue(np.allclose(after, before, rtol=1e-12, atol=1e-9), level)

    def test_independent_noise_breaks_the_gap(self):
        independent, _ = corruption.inject_noise(self.X_train, 0.20, seed=101)
        coupled, _ = corruption.inject_coupled_noise(self.X_train, 0.20, seed=101)
        clean_sd = float(physics.temperature_gap(self.X_train).std(ddof=1))
        self.assertGreater(float(physics.temperature_gap(independent).std(ddof=1)), clean_sd)
        self.assertAlmostEqual(
            float(physics.temperature_gap(coupled).std(ddof=1)), clean_sd, places=9
        )

    def test_coupled_noise_is_reproducible(self):
        a, _ = corruption.inject_coupled_noise(self.X_train, 0.10, seed=103)
        b, _ = corruption.inject_coupled_noise(self.X_train, 0.10, seed=103)
        np.testing.assert_allclose(
            a[config.NUMERIC_FEATURES].to_numpy(), b[config.NUMERIC_FEATURES].to_numpy()
        )

    def test_coupled_noise_keeps_values_positive(self):
        coupled, _ = corruption.inject_coupled_noise(self.X_train, 0.20, seed=101)
        self.assertGreater(float(coupled["Torque [Nm]"].min()), 0.0)
        self.assertGreater(float(coupled["Rotational speed [rpm]"].min()), 0.0)

    def test_diagnostics_has_the_expected_columns(self):
        row = physics.diagnostics(self.X_train, "clean")
        for column in [
            "gap_mean", "gap_sd", "corr_air_process", "corr_speed_torque",
            "power_mean", "power_sd", "power_share_outside_band",
        ]:
            self.assertIn(column, row)
        self.assertAlmostEqual(row["gap_mean"], 10.0, delta=0.1)


if __name__ == "__main__":
    unittest.main()
