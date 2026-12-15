"""CPU-only consistency checks. No weights, CAMUS or device files required."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from a4c_diffusion import ddim
from constrained_recon import guided_ddim
from constrained_eval import temporal_metrics
from rf_constraint import support, adjoint_block, RFConstraint, channel_norm
from dg_diffusion import random_style


class Toy(torch.nn.Module):
    def forward(self,x,y,t):
        return y-.45+.1*x


class Constraints(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.idx=torch.randint(0,18,(4,24))
        self.frac=torch.rand(4,24)
        self.rotation=torch.exp(1j*torch.rand(4,24))
        self.block=(self.idx,self.frac,self.rotation)
        self.das=SimpleNamespace(blocks=[self.block], ns=19)

    def test_adjoint_identity_and_norm(self):
        u=torch.randn(4,19,dtype=torch.complex64)
        z=torch.randn(24,dtype=torch.complex64)
        b=(((1-self.frac)*u.gather(1,self.idx)+self.frac*u.gather(1,self.idx+1))*self.rotation).mean(0)
        adj=adjoint_block(self.block,z[None],19)[0]/4
        torch.testing.assert_close(torch.vdot(b,z),(u.conj()*adj).sum())
        torch.testing.assert_close(channel_norm(self.das,z[None])[0],adj.norm())

    def test_quantized_channel_cap(self):
        iq=torch.randn(2,4,6,dtype=torch.complex64)
        x,z=np.meshgrid(np.arange(6)*.25-80.,np.arange(4)*.25)
        rf=RFConstraint(self.das,x,z,iq,(4,6),'cpu')
        y=torch.full((2,1,4,6),100./255)
        candidate=y.clone()
        candidate[1]+=12./255
        out,ratio,scale=rf.constrain(y,candidate)
        self.assertEqual(scale[0].item(),1.)
        self.assertLess(scale[1].item(),1.)
        torch.testing.assert_close(out[0],y[0])
        self.assertTrue((ratio<=.02).all())
        torch.testing.assert_close(ratio,rf.ratio(out-y))
        self.assertTrue(torch.equal(out*255,(out*255).round()))

    def test_angular_confidence(self):
        a=np.ones((31,8,4),np.complex64)
        np.testing.assert_allclose(support(a),1.)
        a[16:]*=-1
        np.testing.assert_allclose(support(a),0.)
        np.testing.assert_allclose(support(a*0),0.)
        with self.assertRaises(ValueError):
            support(a[:4])

    def test_disabled_controls_and_update(self):
        net=Toy()
        y=torch.rand((3,1,16,16))
        z=torch.randn_like(y)
        out=guided_ddim(net,y,z)
        torch.testing.assert_close(out,ddim(net,y,z))
        torch.testing.assert_close(out, guided_ddim(net,y,z,torch.ones_like(y)))
        self.assertLess(guided_ddim(net,y,z,torch.zeros_like(y)).abs().mean(),out.abs().mean())
        g=F.affine_grid(torch.eye(2,3)[None].repeat(3,1,1),y.shape,align_corners=False)
        motion=dict(grid=g[:,None].expand(-1,2,-1,-1,-1),weight=torch.ones(3,2,16,16))
        u=guided_ddim(net,y,z,motion=motion)
        self.assertLess(u.diff(dim=0).abs().mean(),out.diff(dim=0).abs().mean())

    def test_motion_metric_uses_shared_sector(self):
        arr=np.arange(3*8*8,dtype=np.float32).reshape(3,8,8)
        mask=np.ones((8,8),bool)
        g=F.affine_grid(torch.eye(2,3)[None].repeat(3,1,1),(3,1,8,8),align_corners=False)
        a,b,c=temporal_metrics(arr,arr*0,g[:,None].repeat(1,2,1,1,1),mask)
        np.testing.assert_allclose(a,64.)
        np.testing.assert_allclose(b,0.)
        np.testing.assert_allclose(c,0.)

    def test_source_styles_are_seeded_and_preserve_zero(self):
        inp=torch.rand((5,1,24,20))
        inp[:,:,:4]=0.
        x,y=[random_style(inp,torch.Generator().manual_seed(77)) for _ in range(2)]
        torch.testing.assert_close(x,y)
        self.assertFalse(x[:,:,:4].any())
        self.assertTrue(x.min()>=0 and x.max()<=1)


if __name__=="__main__":
    unittest.main()
