"""Tests for the current protocol, isolated from historical experiments."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from echo_pipeline.coherence import angle_output, combine, require_method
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

    def test_verified_cf_and_dcf_are_available(self):
        for method in ("CF", "DCF"):
            require_method(method)

    def test_wang_cf_and_dcf_are_angle_domain(self):
        # Thirty-one transmit angles, each with one receive sample.  The CF
        # is Eq. (5), and DCF must preserve a coherent signal.
        s = torch.ones(31, 1, 1, dtype=torch.complex64)
        factors = {}
        out = combine(s, "CF", factors)
        self.assertAlmostEqual(float(factors["coherence_factor"]), 1.0)
        torch.testing.assert_close(out, torch.ones(1, dtype=torch.complex64))
        factors = {}
        out = combine(s, "DCF", factors, angles_deg=list(range(-30, 31, 2)))
        self.assertEqual(int(factors["dcf_R"]), 15)
        torch.testing.assert_close(out, torch.ones(1, dtype=torch.complex64))

    def test_wang_literal_equations_and_order(self):
        rng = np.random.default_rng(77)
        a = np.arange(-30, 31, 2)
        s = rng.normal(size=(31, 4, 48)) + 1j * rng.normal(size=(31, 4, 48))
        s *= np.linspace(0, 1, 48)
        y = s.mean(1)
        full = y.mean(0)
        std = y.std(0)
        r = np.maximum(2, np.floor(15.5 * (1 - std / std.max()) ** 2)).astype(int)
        self.assertGreater(len(np.unique(r)), 8)
        for method in ['CF', 'DCF']:
            expected = []
            for k in range(len(full)):
                half = 15 if method == 'CF' else r[k]
                z = y[15-half:16+half, k]
                den = len(z) * np.sum(abs(z)**2)
                expected.append(full[k] * abs(z.sum())**2 / den if den else 0)
            order = rng.permutation(31)
            maps = {}
            value = combine(torch.from_numpy(s[order]), method, maps, a[order])
            np.testing.assert_allclose(value, expected, atol=1e-13)
            if method == 'DCF':
                np.testing.assert_array_equal(maps['dcf_R'], r)
                np.testing.assert_allclose(maps['dcf_sigma'], std)
            again = combine(torch.from_numpy(2j*s), method, angles_deg=a)
            torch.testing.assert_close(again, 2j*value)

    def test_valid_frame_normalization(self):
        y = torch.arange(31).float()[:,None] * torch.tensor([1j, 10j, 1.e6j])
        a = np.arange(-30, 31, 2)
        valid = torch.tensor([True, True, False])
        maps = {}
        v = angle_output(y, 'DCF', a, valid, maps)
        self.assertEqual(maps['dcf_R'].tolist(), [12, 2, 0])
        self.assertEqual(v[-1], 0)
        torch.testing.assert_close(v[:2], angle_output(y[:,:2], 'DCF', a))
        with self.assertRaises(ValueError):
            angle_output(y, 'DCF', np.zeros(31))
        for method in ('CF', 'DCF'):
            z = angle_output(torch.zeros_like(y), method, a)
            self.assertTrue(torch.equal(z, torch.zeros_like(v)))

    def test_full_frame_independent_of_blocks(self):
        m = dict(transmissions=31, receivers=2, samples_per_angle=128,
                 steer_deg=np.arange(-30,31,2), fs_mhz=16., fd_mhz=2.,
                 virtual_xz_mm=[[0, -1.]] * 31, element_xyz_mm=[[0,0,0],[.2,0,0]],
                 offsets_mm=[1.] * 31, peak_mm=0., c_mm_us=1.)
        frame = np.random.default_rng(9).normal(size=(31,2,128))
        x = np.zeros((1,9))
        z = np.linspace(.1,4.5,9)[None]
        maps = {}
        full, valid = reconstruct(frame, m, x, z, factors=maps)
        split, _ = reconstruct(frame, m, x, z, block_size=2)
        for method in ('CF', 'DCF'):
            w = maps[method]['coherence_factor']
            self.assertEqual(w.shape, (9,))
            np.testing.assert_allclose(full[method], split[method], atol=1e-6)
            np.testing.assert_allclose(full[method], full['DAS']*w, atol=1e-6)
            self.assertTrue(np.all(w[~valid.ravel()] == 0))

    def test_scaled_signal(self):
        s = torch.randn(31, 8, 2, dtype=torch.complex64)
        torch.testing.assert_close(combine(s * (2 - 3j), "JCF"), combine(s, "JCF") * (2 - 3j))


class PhysicsTests(unittest.TestCase):
    def test_analytic_point_and_invalid_support(self):
        # Artificial monochromatic point with exact periodic analytic signal.
        m = dict(steer_deg=list(range(-30,31,2)), transmissions=31, receivers=3, samples_per_angle=128,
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
