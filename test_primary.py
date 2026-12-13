"""Regression checks for primary-depth selection on nonuniform channels."""
import unittest

import numpy as np

from algorithms import rmmp


class PrimaryTest(unittest.TestCase):
    def test_native_ranking(self):
        x = (299792458.0 / np.linspace(1.8e9, 0.7e9, 512))**2
        x = np.delete(x, np.arange(50, 80))
        dx = x - x[0]
        y = np.exp((-4 - 40j) * dx) + 0.8 * np.exp((4 + 60j) * dx)
        fit, empty = rmmp.estimate(x, np.stack([y, np.zeros_like(y)]))
        self.assertAlmostEqual(fit.native_mean, x.mean())
        self.assertAlmostEqual(fit.phi[np.argmax(abs(fit.coefficient))], -20, delta=0.1)
        self.assertAlmostEqual(fit.primary, 30, delta=0.1)
        expected = abs(fit.coefficient) * np.exp(fit.alpha * (x.mean() - x[0]))
        np.testing.assert_allclose(fit.mean_amplitude, expected)
        self.assertTrue(np.isnan(empty.primary))
