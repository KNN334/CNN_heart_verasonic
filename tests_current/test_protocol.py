"""Tests for the current protocol, isolated from historical experiments."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from echo_pipeline.coherence import combine, require_method
from echo_pipeline.describe import histogram_statistics
from echo_pipeline.display import bmode, interpolate5
from echo_pipeline.metrics import sharpness, stability
from echo_pipeline.dg import EdgeResidual, losses, source_manifest
from echo_pipeline.beamforming import reconstruct


class CoherenceTests(unittest.TestCase):
    def test_saved_factors(self):
        s = torch.randn(31,64,7,dtype=torch.complex64)
        factors = {}
        out = combine(s, 'JCF', factors)
        weight = factors['transmit_factor'][:,None] * factors['receive_factor'][None]
        torch.testing.assert_close((s*weight).mean((0,1)), out)

    def test_paired_patient_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(10):
                folder = Path(tmp) / f'patient{i+1:04d}'
                folder.mkdir()
                for view in ('2CH','4CH'):
                    (folder / f'{folder.name}_{view}_half_sequence.nii.gz').write_bytes(b'test')
            m = source_manifest(tmp)
            self.assertEqual(m,source_manifest(tmp))
            self.assertEqual({r['split'] for r in m['records']},{'train','validation','test'})
            for a,b in zip(m['records'][::2],m['records'][1::2]):
                self.assertEqual((a['patient'],a['split']),(b['patient'],b['split']))
                self.assertNotEqual(a['view'],b['view'])

    def test_original_equation_4_against_factorization(self):
        torch.manual_seed(4)
        s = torch.randn(3, 4, 5, dtype=torch.complex64)
        weights = torch.zeros_like(s.real)
        for m in range(3):
            for n in range(4):
                products = s[:, n, :][:, None] * s[m, :, :][None]
                weights[m, n] = products.sum((0, 1)).abs().square() / (12 * products.abs().square().sum((0, 1)))
        expected = (weights * s).mean((0, 1))
        torch.testing.assert_close(combine(s, "JCF"), expected)

    def test_zero_and_coherent_signals(self):
        for method in ("DAS", "JCF"):
            self.assertTrue(torch.equal(combine(torch.zeros(31, 64, 2, dtype=torch.complex64), method), torch.zeros(2, dtype=torch.complex64)))
            torch.testing.assert_close(combine(torch.ones(31, 64, 2, dtype=torch.complex64) * (1 + 2j), method), torch.full((2,), 1 + 2j))

    def test_missing_papers_cannot_fall_back(self):
        for method in ("CF", "DCF"):
            with self.assertRaises(NotImplementedError):
                require_method(method)

    def test_scaled_signal(self):
        s = torch.randn(31, 8, 2, dtype=torch.complex64)
        torch.testing.assert_close(combine(s * (2 - 3j), "JCF"), combine(s, "JCF") * (2 - 3j))


class PhysicsTests(unittest.TestCase):
    def test_analytic_point_and_invalid_support(self):
        # Artificial monochromatic point with exact periodic analytic signal.
        m = dict(transmissions=31, receivers=3, samples_per_angle=128,
                 fs_mhz=16., fd_mhz=2., virtual_xz_mm=[[0, -1.]] * 31,
                 element_xyz_mm=[[-.2, 0, 0], [0, 0, 0], [.2, 0, 0]],
                 offsets_mm=[1.] * 31, peak_mm=0., c_mm_us=1.)
        delay = (np.sqrt(4.) - 1) + np.hypot([-.2, 0, .2], 1)
        t = np.arange(128) / 16
        frame = np.broadcast_to(np.cos(2 * np.pi * 2 * (t[None] - delay[:, None])), (31, 3, 128)).copy()
        output, valid = reconstruct(frame, m, np.array([[0., 0.]]), np.array([[1., 100.]]))
        self.assertEqual(valid.tolist(), [[True, False]])
        for value in output.values():
            np.testing.assert_allclose(value, [[1 + 0j, 0]], atol=2e-5)


class AnalysisTests(unittest.TestCase):
    def test_histogram_matches_raw_statistics(self):
        a = np.array([-32768, -2, 0, 1, 2, 32767], dtype=np.int16)
        h = np.bincount(a.astype(int) + 32768, minlength=65536)
        stats = histogram_statistics(h)
        self.assertAlmostEqual(stats["mean"], a.mean())
        self.assertAlmostEqual(stats["median"], np.median(a))
        self.assertAlmostEqual(stats["std_population"], a.std())
        self.assertAlmostEqual(stats["near_fullscale_fraction"], 2 / 6)

    def test_display_reference_and_coordinate_endpoints(self):
        a = np.array([[1., .1], [.001, 0]])
        db, gray = bmode(a, 1.)
        np.testing.assert_allclose(db, [[0, -20], [-60, -60]])
        up = interpolate5(a)
        self.assertEqual(up.shape, (10, 10))
        np.testing.assert_allclose(up[[0, -1], [0, -1]], [1, 0])
        self.assertGreaterEqual(gray.min(), 0)

    def test_physical_gradient_and_stability(self):
        coord = np.arange(0, 20, .1)
        image = np.broadcast_to(coord / 20, (len(coord), len(coord)))
        values = sharpness(image, coord, coord, np.ones_like(image, bool))
        self.assertAlmostEqual(values["lateral_sharpness_per_mm"], .05, places=4)
        self.assertAlmostEqual(values["axial_sharpness_per_mm"], 0)
        self.assertIsNone(values["CNR"])
        self.assertEqual(stability([1., 1., 1.])["coefficient_of_variation"], 0)


class GeneralizationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_initial_identity_and_bounded_residual(self):
        model = EdgeResidual()
        x = torch.rand(2, 1, 32, 38) * .5 + .25
        output, _, residual = model(x)
        torch.testing.assert_close(output, x)
        torch.nn.init.normal_(model.out.weight)
        output, _, residual = model(x)
        self.assertLessEqual(float(residual.abs().max()), .030001)
        self.assertLess(float(residual.mean((1, 2, 3)).abs().max()), 1e-7)
        self.assertEqual(output.shape, x.shape)

    def test_loss_backward(self):
        model = EdgeResidual()
        loss, components = losses(model, torch.rand(2, 1, 32, 32), torch.Generator().manual_seed(1))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(model.out.weight.grad).all())
        self.assertGreater(float(model.out.weight.grad.abs().sum()), 0)

    def test_incomplete_source_cannot_silently_become_a4c_only(self):
        with tempfile.TemporaryDirectory() as root:
            for i in range(10):
                (Path(root) / f"patient{i:04d}").mkdir()
            with self.assertRaises(FileNotFoundError):
                source_manifest(root)


if __name__ == "__main__":
    unittest.main()
