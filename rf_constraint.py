"""31-transmit RF support maps and an adjoint-channel perturbation budget.

D focuses complex baseband channels by linear interpolation and averaging.
D* returns to that domain. It does not invert the Hilbert transform.
It is a propagation surrogate, not a calibrated pulse-echo inverse.
"""
import json
import h5py
import numpy as np
from scipy.ndimage import map_coordinates
import torch
from torch.nn import functional as F

from beamform import DAS, ROOT, metadata, order_rf, read_rf
from cine import coords, records
from diffusion_measured import INPUT, read_frames
from dg_diffusion import OUT, DEVICE

BUDGET = .02
ALPHA = 3*np.log(10.)


def support(iq):
    """Coherence across all angles and agreement of the two sweep directions."""
    if iq.ndim != 3 or len(iq) != 31 or not np.isfinite(iq).all():
        raise ValueError("31 finite complex IQ images required")
    a, b = iq[:16].mean(0), iq[16:].mean(0)
    cf = abs(iq.mean(0))**2/(np.mean(abs(iq)**2,axis=0)+1e-8)
    agreement = (2*np.real(a*np.conj(b))/(abs(a)**2+abs(b)**2+1e-8)).clip(0,1)
    return (np.sqrt(cf.clip(0,1))*agreement).astype(np.float32)


def adjoint_block(block, image, samples):
    """One unnormalized angle. Input [batch,points], output [batch,rx,time]."""
    idx, frac, rotation = block
    q = image[:,None,:]*rotation.conj()[None]
    out = image.new_zeros(len(image),len(idx),samples)
    index = idx.long().unsqueeze(0).expand(len(image),-1,-1)
    out.scatter_add_(2,index,q*(1-frac))
    out.scatter_add_(2,index+1,q*frac)
    return out


@torch.no_grad()
def channel_norm(das, values):
    """Euclidean norm of D* at every image, retaining all channels and angles."""
    v = values.reshape(len(values),-1)
    total = v.real.new_zeros(len(v))
    for block in das.blocks:
        signal = adjoint_block(block,v,das.ns)
        total += torch.view_as_real(signal).square().sum((1,2,3))
    return total.sqrt()/(len(das.blocks)*len(das.blocks[0][0]))


def cartesian(shape):
    return np.meshgrid(np.arange(shape[1])*.25-80.,np.arange(shape[0])*.25)


class RFConstraint:
    """All methods are measured relative to the same 31-transmit channel reference."""
    def __init__(self, das, x, z, measured_iq, shape, device):
        self.das = das
        h,w = shape
        # Reverse scan conversion only for the amplitude change. Retain IQ phase.
        g = np.stack([2*((x+80)/.25+.5)/w-1, 2*(z/.25+.5)/h-1],-1)
        self.grid = torch.as_tensor(g,device=device,dtype=torch.float32)[None]
        self.iq = torch.as_tensor(measured_iq,device=device)
        self.norm = self.projected_norm(self.iq)
        if (self.norm<=0).any():
            raise ValueError("Zero reference")

    def projected_norm(self, iq):
        return torch.cat([channel_norm(self.das,b) for b in iq.split(4)])

    def ratio(self, residual):
        """Phase-preserving log-display correction back-projected onto the channels."""
        d = F.grid_sample(residual,self.grid.expand(len(residual),-1,-1,-1),
                          align_corners=False)[:,0]
        delta = self.iq*torch.expm1(ALPHA*d)
        return self.projected_norm(delta)/self.norm

    @torch.no_grad()
    def constrain(self, y, candidate, budget=BUDGET):
        """Test the final quantized image; shrink until all frames satisfy the bound."""
        if budget <= 0 or len(y)!=len(self.iq):
            raise ValueError("Invalid budget or cine length")
        scale = y.new_ones(len(y))
        for _ in range(8):
            out = (y+(candidate-y)*scale[:,None,None,None]).clamp(0,1)
            out = torch.round(255*out)/255
            ratio = self.ratio(out-y)
            if not torch.isfinite(ratio).all():
                raise ValueError("Invalid adjoint energy")
            if (ratio<=budget).all():
                return out, ratio, scale
            scale *= torch.where(ratio>budget, .93*budget/ratio, 1.)
        raise RuntimeError("Could not enforce the channel budget")


def load_scan(name):
    path = dict(records())[name]
    with np.load(path) as src:
        slots, reference = src["slot"],src["comp31"]
        r, th = src["radius_mm"],src["theta_rad"]
    images, mask = read_frames(INPUT/name)
    meta = json.loads((INPUT/name/"grid.json").read_text("utf8"))
    if (meta["origin_xz_mm"]!=[-80.,0.] or meta["shape_zx"]!=list(mask.shape) or
            not np.isclose(meta["peak_comp31"],abs(reference).max())):
        raise ValueError("Input grid mismatch")
    with h5py.File(ROOT/"原始数据"/(path.parent.name+".mat"),"r") as h:
        m = metadata(h)
        raw = read_rf(h,m)
    order,_ = order_rf(raw)
    np.testing.assert_array_equal(order+1,slots)
    if raw.shape!=(20,31,64,2304):
        raise ValueError("Unexpected channel layout")
    x,z = r[:,None]*np.sin(th),r[:,None]*np.cos(th)
    das = DAS(m,x,z,device=DEVICE)
    ij = coords((r,th),*cartesian(mask.shape))
    gates, rows = [], []
    for j,slot in enumerate(order):
        iq = das(raw[slot])
        diff = np.linalg.norm(iq.mean(0)-reference[j])/np.linalg.norm(reference[j])
        if diff>2.e-4:
            raise ValueError("RF and original comp31 disagree")
        gate = map_coordinates(support(iq),ij,order=1)*mask
        gates.append(gate)
        rows.append(dict(scan=name,frame=j+1,relative_iq_error=diff,
                         mean_support=gate[mask].mean(),weak_fraction=(gate[mask]<.2).mean()))
    OUT.joinpath(name).mkdir(parents=True,exist_ok=True)
    gates=np.stack(gates)
    np.save(OUT/name/"support.npy",gates)
    constraint=RFConstraint(das,x,z,reference,mask.shape,DEVICE)
    return images,mask,torch.tensor(gates,device=DEVICE)[:,None],constraint,rows
