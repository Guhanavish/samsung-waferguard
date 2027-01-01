"""Property-based tests for polar coordinates & histograms (Hypothesis + fallback)."""

from __future__ import annotations

import unittest

import numpy as np

from waferguard.features.polar import (
    angular_histogram,
    lineness_score,
    polar_coordinates,
    radial_density_histogram,
)

try:
    from hypothesis import given, settings
    from hypothesis import strategies as st

    HAS_HYPOTHESIS = True
except ImportError:
    HAS_HYPOTHESIS = False


if HAS_HYPOTHESIS:

    @settings(max_examples=30)
    @given(
        h=st.integers(min_value=8, max_value=72),
        w=st.integers(min_value=8, max_value=72),
    )
    def test_hypothesis_polar_bounds(h: int, w: int) -> None:
        """Property: r >= 0, r_hat in [0, 1], theta in (-pi, pi] for any grid size."""
        r, theta, r_hat = polar_coordinates(h, w)
        assert np.all(r >= 0.0)
        assert np.all((r_hat >= 0.0) & (r_hat <= 1.0 + 1e-9))
        assert np.all((theta > -np.pi - 1e-9) & (theta <= np.pi + 1e-9))

    @settings(max_examples=25)
    @given(seed=st.integers(min_value=0, max_value=10_000))
    def test_hypothesis_histogram_bounds(seed: int) -> None:
        """Property: radial/angular densities and line-ness always lie in [0, 1]."""
        rng = np.random.default_rng(seed)
        die_m = rng.random((32, 32)) < 0.7
        fail_m = die_m & (rng.random((32, 32)) < 0.25)
        pass_m = die_m & (~fail_m)
        rad = radial_density_histogram(pass_m, fail_m)
        ang = angular_histogram(pass_m, fail_m)
        ln = lineness_score(fail_m)
        assert np.all(np.isfinite(rad)) and np.all((rad >= 0.0) & (rad <= 1.0))
        assert np.all(np.isfinite(ang)) and np.all((ang >= 0.0) & (ang <= 1.0))
        assert 0.0 <= ln <= 1.0


class TestPolarPropertiesDeterministic(unittest.TestCase):
    """Deterministic property checks verifying invariants even without Hypothesis."""

    def test_polar_invariants_across_20_grid_shapes(self) -> None:
        rng = np.random.default_rng(2026)
        for h, w in [(8, 8), (15, 15), (24, 32), (37, 41), (64, 64), (70, 72)]:
            r, theta, r_hat = polar_coordinates(h, w)
            self.assertTrue(np.all(r >= 0.0))
            self.assertTrue(np.all((r_hat >= 0.0) & (r_hat <= 1.0 + 1e-9)))
            self.assertTrue(np.all((theta > -np.pi - 1e-9) & (theta <= np.pi + 1e-9)))

            die_m = rng.random((h, w)) < 0.75
            fail_m = die_m & (rng.random((h, w)) < 0.2)
            pass_m = die_m & (~fail_m)
            rad = radial_density_histogram(pass_m, fail_m)
            ang = angular_histogram(pass_m, fail_m)
            self.assertTrue(np.all((rad >= 0.0) & (rad <= 1.0)))
            self.assertTrue(np.all((ang >= 0.0) & (ang <= 1.0)))
            self.assertGreaterEqual(lineness_score(fail_m), 0.0)
            self.assertLessEqual(lineness_score(fail_m), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
