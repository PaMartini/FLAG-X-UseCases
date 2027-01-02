"""Tests for landmark-based CytoNorm mappings."""

import importlib.util
import pickle
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

FDA_AVAILABLE = all(importlib.util.find_spec(name) for name in ("skfda", "KDEpy", "detecta"))
if FDA_AVAILABLE:
    from cytonorm_fda_module import calculate_fda_splines


def make_model(target, reference):
    index = pd.MultiIndex.from_tuples(
        [(0, 1)] * len(target) + [(1, 1)] * len(reference),
        names=["batch", "clusters"],
    )
    data = pd.DataFrame({"A": np.concatenate((target, reference))}, index=index)
    return SimpleNamespace(
        batches=[0, 1],
        clusters=[1],
        channels=["A"],
        _not_calculated={0: [], 1: []},
        _datahandler=SimpleNamespace(get_ref_data_df=lambda: data),
    )


@unittest.skipUnless(FDA_AVAILABLE, "FDA dependencies are not installed")
class FDASplineTests(unittest.TestCase):
    def test_maps_to_reference_and_saved_mapping_reproduces_values(self):
        rng = np.random.default_rng(42)
        target = rng.normal(0, 0.6, 2000)
        reference = rng.normal(1, 0.6, 2000)
        cn = make_model(target, reference)

        calculate_fda_splines(cn, goal=1)

        mapping = cn.splinefuncs.get_spline(0, 1, "A")
        mapped = mapping.transform(target)
        self.assertLess(abs(np.median(mapped) - np.median(reference)), 0.1)
        np.testing.assert_array_equal(cn.splinefuncs.get_spline(1, 1, "A").transform(reference),
                                      reference)
        reloaded = pickle.loads(pickle.dumps(cn.splinefuncs))
        np.testing.assert_array_equal(reloaded.get_spline(0, 1, "A").transform(target), mapped)
        values = np.linspace(mapping.grid[0] - 1, mapping.grid[-1] + 1, 1000)
        self.assertTrue(np.all(np.diff(mapping.transform(values)) >= 0))
        self.assertNotEqual(mapping.transform(values)[0], mapping.transform(values)[1])

    def test_insufficient_data_warns_and_leaves_values_unchanged(self):
        cn = make_model(np.ones(100), np.arange(100.0))
        with self.assertWarnsRegex(UserWarning, "insufficient variation"):
            calculate_fda_splines(cn, goal=1)
        values = np.array([-100., 1., 100.])
        np.testing.assert_array_equal(cn.splinefuncs.get_spline(0, 1, "A").transform(values),
                                      values)

        cn = make_model(np.arange(20.0), np.arange(100.0))
        cn._not_calculated[0].append(1)
        with self.assertWarnsRegex(UserWarning, "fewer than the required"):
            calculate_fda_splines(cn, goal=1)

    def test_multiple_landmarks_align_to_reference_peaks(self):
        rng = np.random.default_rng(2027)
        target = np.concatenate((rng.normal(-2, 0.2, 1500), rng.normal(2, 0.2, 1500)))
        reference = np.concatenate((rng.normal(-1.5, 0.2, 1500), rng.normal(2.5, 0.2, 1500)))
        cn = make_model(target, reference)
        calculate_fda_splines(cn, goal=1)
        mapping = cn.splinefuncs.get_spline(0, 1, "A")
        np.testing.assert_allclose(mapping.transform([-2., 2.]), [-1.5, 2.5], atol=0.1)

    def test_missing_peak_pair_warns_and_leaves_values_unchanged(self):
        from unittest.mock import patch

        cn = make_model(np.arange(100.0), np.arange(100.0) + 1)
        with patch("cytonorm_fda_module.detect_peaks", return_value=np.array([], dtype=int)):
            with self.assertWarnsRegex(UserWarning, "no ordered"):
                calculate_fda_splines(cn, goal=1)
        np.testing.assert_array_equal(cn.splinefuncs.get_spline(0, 1, "A").transform([2., 3.]),
                                      [2., 3.])

    def test_partial_peak_match_warns_but_uses_matched_pair(self):
        from unittest.mock import patch

        cn = make_model(np.arange(100.0), np.arange(100.0) + 1)
        detected = [np.array([1000, 3000]), np.array([1010])]
        with patch("cytonorm_fda_module.detect_peaks", side_effect=detected):
            with self.assertWarnsRegex(UserWarning, "matched 1 of 2 target and 1 reference"):
                calculate_fda_splines(cn, goal=1)
        self.assertIsNotNone(cn.splinefuncs.get_spline(0, 1, "A").grid)

    def test_invalid_goal_and_nonfinite_data_fail(self):
        cn = make_model(np.arange(100.0), np.arange(100.0))
        for goal in ("batch_mean", 9):
            with self.subTest(goal=goal), self.assertRaises(ValueError):
                calculate_fda_splines(cn, goal=goal)
        cn = make_model(np.array([1., np.nan, 2.]), np.arange(100.0))
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            calculate_fda_splines(cn, goal=1)


if __name__ == "__main__":
    unittest.main()
