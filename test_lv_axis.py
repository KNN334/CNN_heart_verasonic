"""Synthetic geometry tests. No CAMUS files, scans or model weights needed."""
import unittest

import numpy as np

from lv_axis import delta, pca, fixed_transform


class LVAxisTests(unittest.TestCase):
    def ellipse(self, angle=32., spacing=(.5, .2)):
        z, x = np.mgrid[-150:151, -100:101]
        x, z = x*spacing[0], z*spacing[1]
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        return ((c*x-s*z)/8)**2 + ((s*x+c*z)/22)**2 <= 1.

    def test_axis_in_physical_coordinates(self):
        for angle in (32., -25., 80., -80.):
            mask = self.ellipse(angle)
            value, ratio = pca(mask, (.5, .2))
            self.assertLess(delta(angle, value), .2)
            self.assertGreater(ratio, 6.)
        self.assertEqual(delta(89., -89.), 2.)
        self.assertEqual(delta(20., 200.), 0.)

    def test_preserve_grid_and_reuse_angle(self):
        mask = self.ellipse()
        t = fixed_transform(mask.shape, (.5, .2), mask, trusted=True)
        self.assertEqual(t.status, 'aligned')
        self.assertAlmostEqual(np.linalg.det(t.matrix), 1.)
        a = np.stack([mask, self.ellipse(42.)])
        b = t.apply(a, labels=True)
        self.assertLess(delta(pca(b[0], (.5, .2))[0], 0.), .3)
        self.assertLess(delta(pca(b[1], (.5, .2))[0], 10.), .3)
        restored = t.apply(b, labels=True, inverse=True)
        self.assertEqual(restored.shape, a.shape)
        self.assertEqual(restored.dtype, a.dtype)
        self.assertLess(np.sum(restored != a)/np.sum(a), .02)
        soft = t.apply(a.astype('float32'))
        self.assertTrue(((soft > 0) & (soft < 1)).any())
        self.assertEqual(t.apply(soft, inverse=True).shape, a.shape)

    def test_untrusted_or_degenerate_identity(self):
        mask = self.ellipse()
        broken = mask.copy()
        broken[10, 10] = True
        z, x = np.mgrid[-150:151, -100:101]
        for m, trusted, status in [(None, False, 'untrusted'), (mask, False, 'untrusted'),
                                   (np.zeros_like(mask), True, 'small'),
                                   (x*x+z*z < 60**2, True, 'degenerate'),
                                   (np.ones_like(mask), True, 'truncated'),
                                   (broken, True, 'fragmented')]:
            t = fixed_transform(mask.shape, (.25, .25), m, trusted=trusted)
            self.assertEqual(t.status, status)
            np.testing.assert_array_equal(t.apply(mask), mask)

    def test_bad_inputs(self):
        mask = self.ellipse()
        with self.assertRaises(ValueError):
            pca(mask, (1., 0.))
        with self.assertRaises(ValueError):
            fixed_transform(mask.shape, (1., 1.), 2*mask, trusted=True)
        with self.assertRaises(ValueError):
            fixed_transform(mask.shape, (1., 1.)).apply(mask[1:])


if __name__ == '__main__':
    unittest.main()
