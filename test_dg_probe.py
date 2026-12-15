"""Data-independent checks for the CAMUS domain generalization protocol."""
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from dg_probe import heldout_styles, normalize, objective, paired_summary, predict_dg, style
from lv_probe import dice


class DomainGeneralizationTests(unittest.TestCase):
    def test_no_batch_statistics_in_normalization(self):
        x = torch.full((1, 1, 24, 24), .15)
        batch = torch.cat([x, 2*x, torch.zeros_like(x)])
        scaled = normalize(batch)
        torch.testing.assert_close(normalize(x), scaled[:1])
        torch.testing.assert_close(scaled[0], scaled[1])
        self.assertFalse(scaled[2].any())

    def test_style_seed_range_and_black_regions(self):
        x = torch.zeros(3, 1, 35, 42)
        x[..., 8:21, 7:25] = .35
        a = style(x, torch.Generator().manual_seed(111))
        b = style(x, torch.Generator().manual_seed(111))
        torch.testing.assert_close(a,b)
        self.assertFalse(a[..., :4, :].any())
        self.assertFalse(torch.equal(a[0],a[1]))
        for y in (a, *dict(heldout_styles(x)).values()):
            self.assertEqual(x.shape, y.shape)
            self.assertTrue(((0<=y) & (y<=1)).all())

    def test_heldout_chain_quantization(self):
        x = torch.linspace(0.,1.,100).reshape(1,1,10,10)
        test = dict(heldout_styles(x))
        torch.testing.assert_close(x,test["native"])
        for method, scale in [("low_log5",31.), ("ripple_s6",63.)]:
            y = test[method]*scale
            torch.testing.assert_close(y,y.round())
            self.assertAlmostEqual(y[0,0,0,0].item(),0.)

    def test_objective_pairs(self):
        y = torch.ones(2,1,10,10)
        z = torch.zeros_like(y, requires_grad=True)
        val = objective(torch.cat([z,z]),y)
        expected = F.binary_cross_entropy_with_logits(z,y)+1.-dice(z.sigmoid(),y).mean()
        torch.testing.assert_close(val,expected)
        val.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        with self.assertRaises(ValueError):
            objective(z,y)

    def test_paired_summary(self):
        rows = [dict(case=n, phase=p, style="native", model=m,
                     dice=.5+.1*(m=="domain"), hd95_mm=n+1.-int(m=="domain"))
                for n in (2,3) for m in ("baseline","rms_only","domain") for p in ("ED","ES")]
        result = paired_summary(rows)
        domain = [r for r in result if r["model"]=="domain"]
        self.assertEqual(len(domain),2)
        self.assertEqual(domain[0]["cases"],2)
        self.assertAlmostEqual(domain[0]["lo95"],.1)
        self.assertAlmostEqual(domain[1]["hi95"],-1.)
        self.assertEqual(domain[1]["improved"],2)
        with self.assertRaises(ValueError):
            paired_summary(rows[:-1])
        with self.assertRaises(ValueError):
            paired_summary(rows+[rows[0]])

    def test_prediction_original_grid_and_threshold(self):
        image = torch.ones(8, 1, 22, 35)
        image[:2] = 0.
        model = torch.nn.Conv2d(1,1,1)
        with torch.no_grad():
            model.weight.fill_(1.)
            model.bias.fill_(-.1)
        pred = predict_dg(model,image)
        self.assertEqual(pred.dtype,np.bool_)
        self.assertEqual(pred.shape,(8,22,35))
        self.assertFalse(pred[:2].any())
        self.assertTrue(pred[2:].all())
        with self.assertRaises(ValueError):
            predict_dg(model, image[:,0])


if __name__ == "__main__":
    unittest.main()
