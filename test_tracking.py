"""Synthetic reference tests for Cartesian envelope tracking."""

import unittest

import numpy as np
from scipy import ndimage

from tracking import _ncc, track


class TrackingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        # The magnitude of a blurred complex field mimics a speckle envelope.
        iq = rng.standard_normal((2, 160, 240)).astype(np.float32)
        self.a = np.hypot(*ndimage.gaussian_filter(iq, (0, 1, 1.5)))
        z, x = np.indices(self.a.shape)
        self.mask = (abs(x-120) < z) & (np.hypot(z, x-120) < 156)

    def test_fft_against_direct_correlation(self):
        template = self.a[50:67, 65:82]
        search = self.a[45:68, 63:86]
        expected = np.empty((7, 7))
        for z, x in np.ndindex(expected.shape):
            candidate = search[z:z+17, x:x+17]
            expected[z, x] = np.corrcoef(template.ravel(), candidate.ravel())[0, 1]
        actual = _ncc(template[None], search[None])[0]
        np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_subpixel_and_coarse_motion(self):
        for dz, dx in [(0.3, -0.65), (-4.7, 5.2)]:
            with self.subTest(dz=dz, dx=dx):
                b = 3.0 * ndimage.shift(self.a, (dz, dx)) + 0.4
                d = track(self.a, b, self.mask, 0.4)
                error = np.hypot(d['dz_mm'] - dz*0.4, d['dx_mm'] - dx*0.4)
                self.assertGreater(np.isfinite(error).sum(), 80)
                self.assertLess(np.nanmedian(error), 0.04)
                self.assertLess(np.nanpercentile(error, 95), 0.1)
                np.testing.assert_array_equal(np.isfinite(error), np.isfinite(d['ncc']))

    def test_stationary_image_mask_and_missing_samples(self):
        self.mask[116, 102] = False
        self.a[120, 150] = np.nan
        d = track(self.a, self.a, self.mask, 0.4)
        # With zero motion, every complete 23x23 fine search should match.
        allowed = ndimage.minimum_filter(
            self.mask & np.isfinite(self.a), size=23, mode='constant', cval=0)
        valid = np.isfinite(d['ncc'])
        np.testing.assert_array_equal(valid, allowed[d['z_px'], d['x_px']])
        np.testing.assert_allclose(d['ncc'][valid], 1, atol=1e-6)
        np.testing.assert_allclose(d['dx_mm'][valid], 0, atol=1e-6)
        np.testing.assert_allclose(d['dz_mm'][valid], 0, atol=1e-6)

    def test_no_signal(self):
        for a in [np.zeros_like(self.a), np.full_like(self.a, 2.1)]:
            d = track(a, a, self.mask, 0.4)
            for key in ('dx_mm', 'dz_mm', 'ncc'):
                self.assertTrue(np.isnan(d[key]).all())


if __name__ == '__main__':
    unittest.main()
