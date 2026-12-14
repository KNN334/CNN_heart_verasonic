"""Synthetic beamforming checks and one read-only Verasonics integration test."""

import unittest

import h5py
import numpy as np

from beamform import C, ROOT, DAS, doppler_compound, metadata, order_rf, read_rf


class BeamformTests(unittest.TestCase):
    def test_fractional_delay_focus(self):
        # Simulate the same off-axis point for two diverging wave sources.
        xe = np.linspace(-5, 5, 16)
        xs, zs = np.array([-2., 2.]), np.array([-7., -7.])
        offsets = np.hypot(xe - xs[:, None], zs[:, None]).min(axis=1)
        m = dict(elem=xe, xs=xs, zs=zs, offsets=offsets, peak_mm=1.2,
                 samples=512, fs=12., fd=3.)
        tx = np.hypot(3-xs, 20-zs) - offsets
        rx = np.hypot(3-xe, 20)
        t = np.arange(512)/12 - (tx[:, None] + rx + 1.2)[:, :, None]/C
        rf = np.cos(2*np.pi*3*t) * np.exp(-(t/.4)**2)
        x, z = np.meshgrid([0., 3., 6.], [18., 20., 22.])
        iq = DAS(m, x, z, device="cpu")(rf)
        np.testing.assert_allclose(iq[:, 1, 1], 1+0j, atol=.015)
        np.testing.assert_array_equal(abs(iq).reshape(2, -1).argmax(1), [4, 4])

    def test_doppler_motion_and_steering(self):
        # A constant tissue phase rate plus opposing angular phase slopes.
        angle = np.r_[np.arange(-30, 31, 4), np.arange(28, -29, -4)]
        static = np.exp(.007j * angle[:, None, None])
        iq = static * np.exp(.25j * (np.arange(31)-23)[:, None, None])
        corrected, coherence = doppler_compound(iq, target=23)
        np.testing.assert_allclose(corrected, static.mean(0), atol=1e-6)
        np.testing.assert_allclose(coherence, 1, atol=1e-6)
        # Isolated nonzero transmits have no usable lag-one pairs.
        iq[::2] = 0
        corrected, coherence = doppler_compound(iq)
        np.testing.assert_array_equal(coherence, 0)
        np.testing.assert_allclose(corrected, iq.mean(0), atol=1e-6)

    def test_ring_order(self):
        phase = np.linspace(0, 2, 9)
        signal = np.zeros((9, 1, 1, 400))
        signal[:, 0, 0, 310:312] = np.stack((np.cos(phase), np.sin(phase)), axis=1)
        for shift in (0, 3, 8):
            data = np.roll(signal, shift, axis=0)
            order, corr = order_rf(data)
            np.testing.assert_array_equal(data[order], signal)
            np.testing.assert_allclose(corr.min(), np.cos(2))

    def test_a4c_rf_and_display(self):
        paths = sorted((ROOT / "原始数据").glob("*_A4C.mat"))
        if not paths:
            self.skipTest("Local A4C recording unavailable")
        path = paths[0]
        with h5py.File(path) as h:
            m = metadata(h)
            rf = read_rf(h, m)
            self.assertEqual(rf.shape, (20, 31, 64, 2304))
            np.testing.assert_array_equal(m["select"] + 1, [29, 24, 19])
            np.testing.assert_array_equal(m["channels"], np.arange(32, 96))
            self.assertLess(m["delay_err_wl"], 1e-10)
            np.testing.assert_array_equal(np.sort(order_rf(rf)[0]), np.arange(20))
            # Independent correspondence for this asynchronous display buffer.
            imgs = h[h["ImgData"][0, 0]][:, 0].transpose(0,2,1)
            img = imgs[0]
        row, col = np.where(img > 0)
        keep = np.flatnonzero((row > 150) & (row < 430))[::150]
        i, j = row[keep], col[keep]
        x, z = (j - 211)*.875*.55, i*.5*.55
        iq = DAS(m, x, z, device="cpu")(rf[16])
        signals = np.vstack([abs(iq.mean(0)), imgs[:,i,j]])
        cc = np.corrcoef(np.log(np.maximum(signals,1.e-6)))[0, 1:]
        self.assertGreater(np.nanmax(cc), .75)


if __name__ == "__main__":
    unittest.main()
