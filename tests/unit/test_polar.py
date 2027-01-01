"""Unit tests for polar wafer geometry, edge cases, and FeatureExtractor strategies."""

from __future__ import annotations

import unittest

import numpy as np

from waferguard.core.protocols import FeatureExtractor
from waferguard.data.loaders import _make_synthetic_wafer_map
from waferguard.data.wafer_maps import wafer_to_3ch
from waferguard.features.polar import (
    DEFAULT_EXTRACTORS,
    angular_histogram,
    extract_polar_features,
    lineness_score,
    polar_coordinates,
    radial_density_histogram,
)


class TestPolarGeometry(unittest.TestCase):
    """Verify PRD Section 5.1 formulas, edge cases, and class separation."""

    def test_center_die_and_even_width_and_pi_sector(self) -> None:
        # Odd grid has exact center at (2, 2) with r == 0 -> theta == 0
        r_odd, th_odd, rh_odd = polar_coordinates(5, 5)
        self.assertEqual(r_odd[2, 2], 0.0)
        self.assertEqual(th_odd[2, 2], 0.0)
        self.assertEqual(rh_odd[2, 2], 0.0)

        # Even grid has center between dies -> symmetric r > 0 everywhere
        r_even, _th_even, _rh_even = polar_coordinates(64, 64)
        self.assertGreater(float(r_even.min()), 0.0)
        self.assertAlmostEqual(float(r_even[0, 0]), float(r_even[63, 63]), places=6)

        # atan2(0, -1) = pi lands in the last angular sector (index 15)
        pass_m = np.ones((5, 5), dtype=bool)
        fail_m = np.zeros((5, 5), dtype=bool)
        fail_m[2, 0] = True  # x = -2, y = 0 -> theta = pi
        ang = angular_histogram(pass_m, fail_m, n_sectors=16)
        self.assertGreater(float(ang[15]), 0.0)

    def test_empty_wafer_returns_zeros_without_div_by_zero(self) -> None:
        empty = np.zeros((64, 64), dtype=bool)
        rad = radial_density_histogram(empty, empty)
        ang = angular_histogram(empty, empty)
        self.assertTrue(np.all(rad == 0.0))
        self.assertTrue(np.all(ang == 0.0))
        self.assertEqual(lineness_score(empty), 0.0)

    def test_polar_features_separate_center_donut_edge_ring_and_scratch(self) -> None:
        rng = np.random.default_rng(2026)
        patterns = ("Center", "Donut", "Edge-Ring", "Scratch")
        maps = np.stack(
            [wafer_to_3ch(_make_synthetic_wafer_map(p, 64, 64, rng)) for p in patterns],
            axis=0,
        )
        for ext in DEFAULT_EXTRACTORS:
            self.assertIsInstance(ext, FeatureExtractor)

        df = extract_polar_features(maps)
        self.assertEqual(len(df), 4)
        # Center peaks in center_ratio; Donut peaks in donut_ratio; Edge-Ring in edge_ratio
        self.assertGreater(float(df.loc[0, "center_ratio"]), float(df.loc[2, "center_ratio"]))
        self.assertGreater(float(df.loc[1, "donut_ratio"]), float(df.loc[0, "donut_ratio"]))
        self.assertGreater(float(df.loc[2, "edge_ratio"]), float(df.loc[1, "edge_ratio"]))
        # Scratch line-ness > 0.85 and much higher than Center/Edge-Ring
        self.assertGreater(float(df.loc[3, "lineness"]), 0.85)
        self.assertGreater(float(df.loc[3, "lineness"]), float(df.loc[2, "lineness"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
