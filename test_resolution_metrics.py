"""Synthetic checks for the texture and tracking summaries."""
from contextlib import nullcontext
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import resolution_metrics as metrics


class TextureTests(unittest.TestCase):
    def test_gaussian_autocorrelation_in_physical_units(self):
        # Correlation of a Gaussian of width sigma is exp(-lag^2/(4*sigma^2)).
        sigma = .8
        pitch = np.array([.08, .13, .21])
        x = (np.arange(401)-200) * pitch[:, None]
        lines = np.exp(-.5*(x/sigma)**2)
        expected = 4*sigma*np.sqrt(np.log(2))
        self.assertAlmostEqual(metrics.acf_width(lines, pitch), expected, delta=.01)
        for k in range(len(lines)):
            width = metrics.acf_width(lines[k:k+1], pitch[k])
            self.assertAlmostEqual(width, expected, delta=.01)
        with self.assertRaises(ValueError):
            metrics.acf_width(np.ones((5, 20)), .2)

    def test_gain_uses_linear_amplitude_and_moco_quartiles(self):
        x = np.arange(101.)
        y = np.where(x <= 25, x*.1, x*.5)
        np.testing.assert_allclose(metrics.gain_db(x, y), [-20, 20*np.log10(.5)])
        with self.assertRaises(ValueError):
            metrics.gain_db(x*0, y)

    def test_background_and_static_scan(self):
        r = np.linspace(10., 125., 461)
        theta = np.deg2rad(np.linspace(-37.5, 37.5, 160))
        grid = metrics.Texture(r, theta)
        fixed = np.ones((len(r), len(theta)))
        np.testing.assert_allclose(grid.residual(fixed), 0., atol=1e-12)
        x = np.random.default_rng(31).normal(size=(2, *fixed.shape)).astype(np.complex64)
        data = dict(radius_mm=r, theta_rad=theta, slot=np.array([2, 1]),
                    standard=x, comp31=x, moco31=x, cf31=x*.5)
        with patch.object(metrics.np, "load", return_value=nullcontext(data)), \
                patch.object(metrics, "metadata", return_value={"near_static": True}), \
                patch.object(metrics, "save_csv") as save, patch.object(metrics, "track") as track:
            metrics.evaluate(Path("example"))
        track.assert_not_called()
        save.assert_called_once()
        path, rows = save.call_args.args
        self.assertEqual(path.name, "per_frame.csv")
        self.assertEqual(len(rows), 6)
        for row in rows:
            self.assertAlmostEqual(row["moco31_axial_mm"], row["cf31_axial_mm"])
            self.assertAlmostEqual(row["moco31_lateral_mm"], row["cf31_lateral_mm"])
            self.assertAlmostEqual(row["weak_db"], 20*np.log10(.5))
            self.assertAlmostEqual(row["strong_db"], 20*np.log10(.5))

    def test_tracking_common_support(self):
        class Grid:
            track_mask = np.ones((3, 3), bool)
            step = .4
        env = dict(moco31=np.zeros((3, 3)), cf31=np.zeros((3, 3)))
        a = dict(ncc=np.array([.8, .7, np.nan]), dx_mm=np.array([3., 0., np.nan]),
                 dz_mm=np.array([4., 0., np.nan]))
        b = dict(ncc=np.array([.9, np.nan, .6]), dx_mm=np.array([0., np.nan, 5.]),
                 dz_mm=np.array([0., np.nan, 0.]))
        with patch.object(metrics, "track", side_effect=[a, b]):
            pair = metrics.agreement(1, Grid(), env, env)
        self.assertEqual([pair[k] for k in metrics.COUNTS], [2, 2, 1])
        self.assertEqual([pair[k] for k in metrics.MOTION], [5., .8, .9])
        b["ncc"][0] = np.nan
        with patch.object(metrics, "track", side_effect=[a, b]):
            pair = metrics.agreement(1, Grid(), env, env)
        self.assertEqual(pair["common_vectors"], 0)
        self.assertIsNone(pair["mepd_mm"])


if __name__ == "__main__":
    unittest.main()
