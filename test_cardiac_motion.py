"""Synthetic motion and temporal residual guidance tests, CPU only."""
import unittest

import numpy as np
from scipy import ndimage as ndi
import torch

from cardiac_motion import _confidence, _normalize, checks, estimate, temporal_update


class MotionTests(unittest.TestCase):
    def test_translation(self):
        rng = np.random.default_rng(14)
        a = ndi.gaussian_filter(rng.random((96,120), dtype=np.float32), 1.1)
        a = (a-a.min())/np.ptp(a)
        frames = np.stack([a, ndi.shift(a, (2.25,-3.5), order=3).clip(0,1)])
        mask = np.ones_like(a, bool)
        d = estimate(frames, mask)
        u, w = d["grid"], d["weight"]
        self.assertEqual(u.shape, (2,2,96,120,2))
        self.assertEqual(u.dtype, np.float32)
        self.assertEqual(w.dtype, np.float32)
        self.assertTrue(np.all((w>=0)&(w<=1)))
        self.assertFalse(w[0,0].any() or w[-1,1].any())
        z, x = np.indices(a.shape)
        for i, slot, direction in [(0,1,1), (1,0,-1)]:
            q = u[i,slot]
            error = np.hypot((q[:,:,0]+1)*60-.5-x+3.5*direction,
                             (q[:,:,1]+1)*48-.5-z-2.25*direction)
            self.assertLess(np.percentile(error[20:-20,20:-20], 95), .15)
            self.assertGreater(w[i,slot,20:-20,20:-20].mean(), .85)
        raw, warped, _ = checks(frames, mask, **d)
        self.assertLess(warped, .25*raw)
        y = torch.from_numpy(frames[:,None])
        fused = temporal_update(y, torch.from_numpy(u), torch.from_numpy(w))
        self.assertLess((fused-y).abs().mean(), .02)

    def test_no_wrap_and_no_cascade(self):
        identity = _normalize(np.indices((6,7), np.float32), 6,7)
        grid = torch.from_numpy(identity).expand(3,2,-1,-1,-1)
        w = torch.ones((3,2,6,7))
        r = torch.tensor([0.,2.,7.])[:,None,None,None].expand(3,1,6,7).clone()
        r.requires_grad_(True)
        res = temporal_update(r,grid,w)
        expected = torch.tensor([1.,3.,4.5])[:,None,None,None].expand_as(res)
        torch.testing.assert_close(res, expected)
        torch.testing.assert_close(temporal_update(r,grid,w*0), r)
        torch.testing.assert_close(temporal_update(r,grid,w,0.), r)
        torch.testing.assert_close(temporal_update(r[:1],grid[:1],w[:1]), r[:1])
        res.sum().backward()
        self.assertTrue(torch.isfinite(r.grad).all())

    def test_reject_inconsistent_or_unsupported_sources(self):
        a = np.random.default_rng(31).random((64,64), dtype=np.float32)
        p = np.indices(a.shape, np.float32)
        zero = np.zeros_like(p)
        mask = np.ones_like(a)
        mask[:, :8] = 0.
        _, match = _confidence(a,a,zero,zero,p,mask)
        self.assertFalse(match[:,:8].any())
        self.assertTrue((match[:,8:]>.99).all())
        _, reverse_mismatch = _confidence(a,a,zero,zero+4.,p,mask)
        self.assertFalse(reverse_mismatch.any())
        b = a.copy()
        b[10:30,10:30] = 0.
        _, occluded = _confidence(a,b,zero,zero,p,mask)
        self.assertFalse(occluded[14:26,14:26].any())
        _, untextured = _confidence(a*0,a*0,zero,zero,p,mask)
        self.assertFalse(untextured.any())

    def test_bad_shape_range_strength(self):
        with self.assertRaises(ValueError):
            estimate(np.ones((1,3,4)), np.ones((4,3)))
        with self.assertRaises(ValueError):
            estimate(np.ones((1,3,4))*2, np.ones((3,4)))
        with self.assertRaises(ValueError):
            temporal_update(torch.ones((1,1,4,5)), torch.ones((1,2,4,5,2)),
                            torch.ones((1,2,4,5)), -1.)


if __name__ == "__main__":
    unittest.main()
