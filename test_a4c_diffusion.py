"""Synthetic tests for the CAMUS restoration and segmentation protocol."""
import unittest

import numpy as np
import torch

from a4c_diffusion import (SPLITS, Denoiser, diffuse, ddim, limit, restore,
                           unsharp, SCALE)
from diffusion_eval import fidelity, synthetic, summarize, METHODS
from diffusion_measured import as_image, feather
from diffusion_point import X, valley
from lv_probe import boundary_scores, pack, unpack
from lv_transfer import component_stats


class Perfect(torch.nn.Module):
    def forward(self, x, y, t):
        return 2*y-1.


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(14)
        self.y = torch.rand(1, 1, 25, 31)

    def test_patients(self):
        all_cases = sum([list(g) for g in SPLITS.values()], [])
        self.assertEqual(all_cases, list(range(1, 95)))
        self.assertEqual([len(r) for r in SPLITS.values()], [56, 19, 19])

    def test_diffusion_endpoints_and_ddim(self):
        y = self.y
        z = torch.randn_like(y)
        torch.testing.assert_close(diffuse(y, z, torch.tensor(0.)), y)
        torch.testing.assert_close(diffuse(y, z, torch.tensor(1.)), z)
        torch.testing.assert_close(ddim(Perfect(), y, z), SCALE*(2*y-1))
        self.assertEqual(Denoiser()(z, y, torch.ones(1, 1, 1, 1)).shape, y.shape)
        with self.assertRaises(ValueError):
            ddim(Perfect(), y, z, 0)

    def test_bounds_and_determinism(self):
        y = self.y
        noise = torch.randn((2,) + y.shape)
        a, sd = restore(Perfect(), y, noise)
        b, _ = restore(Perfect(), y, noise)
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(sd, torch.zeros_like(sd))
        self.assertLessEqual(np.max(abs(as_image(a).astype(int)-as_image(y))), 12)
        with self.assertRaises(ValueError):
            restore(Perfect(), y, noise[:1])
        for f in (limit, unsharp):
            level = torch.full_like(y, .41)
            torch.testing.assert_close(f(level), level if f is unsharp else level*0)

    def test_field_and_odd_width(self):
        mask = np.pad(np.ones((47, 47), dtype=bool), 2)
        w = feather(mask, "cpu").numpy()
        self.assertFalse(w[~mask].any())
        self.assertEqual(w[25,25], 1)
        self.assertEqual(w[4,4], 0)
        self.assertEqual(synthetic(self.y, torch.Generator()).shape, self.y.shape)

    def test_probe_geometry(self):
        x = torch.ones(2, 1, 31, 47)
        restored = unpack(pack(x), (31,47))
        self.assertEqual(restored.shape, x.shape)
        torch.testing.assert_close(restored[:,:,4:-4], x[:,:,4:-4])
        a = np.zeros((30,30), bool)
        a[4:14,3:13] = True
        b = np.roll(a, 1, axis=1)
        self.assertEqual(boundary_scores(a,a), (1.,0.))
        self.assertEqual(boundary_scores(a,b), (.9,.308))
        self.assertEqual(boundary_scores(~np.ones_like(a),a)[0], 0.)
        with self.assertRaises(ValueError):
            boundary_scores(a, np.zeros_like(a))
        a[16:21, 22:27] = True
        self.assertEqual(component_stats(a), (125,.8,2))
        self.assertEqual(component_stats(np.zeros_like(a)), (0,0.,0))

    def test_fidelity_and_pairing(self):
        x = np.zeros((12, 12), np.float32)
        region = np.ones_like(x, bool)
        self.assertEqual(fidelity(x,x,region), (None,1.))
        self.assertAlmostEqual(fidelity(x,x+.1,region)[0], 20., places=5)
        rows = [dict(case=n, phase=p, method=m, psnr_db=n, ssim=1.,
                     dice=float(m=="diffusion"), hd95_mm=1.)
                for n in [1,2] for p in ["ED","ES"] for m in METHODS]
        result = next(r for r in summarize(rows) if r["metric"]=="dice" and r["method"]=="diffusion")
        self.assertEqual(result["lo95"], 1.)
        self.assertEqual(result["improved"], 2)
        with self.assertRaises(ValueError):
            summarize(rows[:-1])

    def test_two_point_sign(self):
        db = np.full_like(X, -18.)
        db[X==3] = -10.
        db[X==-3] = -8.
        self.assertEqual(valley(db,6.), -8.)


if __name__ == "__main__":
    unittest.main()
