"""Tests on generated point data only. No measured RF or checkpoint required."""
import unittest

import numpy as np
import torch

import psf_benchmark as psf


class PointBenchmarkTests(unittest.TestCase):
    def test_acquisition_geometry(self):
        m = psf.geometry()
        np.testing.assert_allclose(np.diff(m["elem"]), .254)
        np.testing.assert_allclose(m["elem"][[0, -1]], [-8.001, 8.001])
        np.testing.assert_allclose(np.hypot(m["xs"], m["zs"]), 8.128)
        np.testing.assert_array_equal(m["select"] + 1, [29, 24, 19])
        np.testing.assert_allclose(np.rad2deg(m["steer"][m["select"]]), [-20, 0, 20])
        self.assertAlmostEqual(m["fs"], 4 * m["fd"])
        self.assertAlmostEqual(m["peak_mm"], 1.25048)

    def test_width_and_sidelobe(self):
        x = np.linspace(-2, 2, 2001)
        y = 3. * np.exp(-.5 * ((x - .05) / .2) ** 2)
        self.assertAlmostEqual(psf.main_width(x, y), .4 * np.sqrt(.6 * np.log(10)), 5)
        self.assertIsNone(psf.sidelobe_db(y))
        # A remote peak above half amplitude must not change the main width.
        lobes = np.array([0., .1, 0., 1., 0., .8, 0.])
        self.assertAlmostEqual(psf.sidelobe_db(lobes), 20 * np.log10(.8))
        self.assertAlmostEqual(psf.main_width(np.arange(7), lobes), 2 * (1 - psf.LEVEL))
        with self.assertRaises(ValueError):
            psf.main_width(np.arange(5), np.ones(5))

    def test_angular_coherence(self):
        iq = np.zeros((31, 3), dtype=np.complex64)
        iq[:, 0] = 1j
        iq[0, 1] = -1j
        standard, mean, weighted, soft = psf.compound(iq, psf.geometry()["select"])
        np.testing.assert_allclose(soft,.5*(mean+weighted))
        np.testing.assert_allclose(standard, [1j, 0, 0])
        np.testing.assert_allclose(mean, [1j, -1j / 31, 0])
        np.testing.assert_allclose(weighted, [1j, -1j / 31 ** 1.5, 0], atol=1e-7)

    def test_static_point(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(min(threads, 4))
        x = np.linspace(-5., 5., 501)
        z = np.linspace(-.6, .6, 121)
        axial, lateral = psf.profiles(psf.geometry(), 70., axial=z, lateral=x)
        np.testing.assert_allclose(lateral, lateral[:, ::-1], atol=1e-5)
        for a, b in zip(axial, lateral):
            self.assertLessEqual(abs(z[a.argmax()]), .01)
            self.assertAlmostEqual(x[b.argmax()], 0.)
            self.assertAlmostEqual(psf.main_width(z, a), .35, delta=.02)
            self.assertAlmostEqual(psf.main_width(x, b), 2.55, delta=.2)


if __name__ == "__main__":
    unittest.main()
