"""Offline Verasonics v7.3 RF -> per-transmit IQ. Units are mm, us, MHz."""
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter
import torch

ROOT = Path(__file__).resolve().parent
C = 1.540  # mm/us, from a3_2vFlashAngles.m
ANGLES = np.array([-20., 0., 20.])
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def field(h, path, i=0):
    """Resolve a MATLAB struct array reference, in MATLAB linear order."""
    d = h[path]
    if d.dtype == object:
        d = h[d[i, 0]]
    return d[()].ravel()


def metadata(h):
    def tx(key):
        return np.stack([field(h, "TX/" + key, i) for i in range(n)])

    n = len(h["TX/Steer"])
    nt, nch, ns = h[h["RcvData"][0, 0]].shape
    if len(h["Receive/framenum"]) != n * nt or n != 31:
        raise ValueError("Expected complete 31-transmission frames")
    starts = np.array([field(h, "Receive/startSample", i)[0] for i in range(n)], int) - 1
    ends = np.array([field(h, "Receive/endSample", i)[0] for i in range(n)], int)
    if not (starts[0] == 0 and np.all(ends - starts == ends[0]) and
            np.array_equal(starts[1:], ends[:-1]) and ends[-1] <= ns):
        raise ValueError("Unexpected acquisition packing")
    for i in range(nt):
        for j in (0, n - 1):
            k = i*n + j
            if (field(h, "Receive/framenum", k)[0] != i+1 or
                    field(h, "Receive/acqNum", k)[0] != j+1 or
                    field(h, "Receive/startSample", k)[0] != starts[j]+1 or
                    field(h, "Receive/endSample", k)[0] != ends[j]):
                raise ValueError("Receive layout changed within this scan")
    elem = h["Trans/ElementPos"][0]
    channels = field(h, "Trans/Connector").astype(int) - 1
    if (''.join(map(chr, field(h, "Trans/units"))) != 'mm' or
            not np.all(np.diff(channels) == 1) or not 0 <= channels[0] <= channels[-1] < nch or
            len(elem) != len(channels) or not np.allclose(tx("Origin"), 0) or
            not np.allclose(tx("Apod"), 1) or not np.allclose(field(h, "Receive/Apod"), 1) or
            field(h, "Receive/startDepth")[0] != 0 or field(h, "Trans/lensCorrection")[0] != 0):
        raise ValueError("Unexpected geometry, receive offset or aperture")
    fc = field(h, "Trans/frequency")[0]
    wl = C / fc
    steer = tx("Steer")[:, 0]
    select = np.array([np.abs(np.degrees(steer)-a).argmin() for a in ANGLES])
    if not np.allclose(np.degrees(steer[select]), ANGLES):
        raise ValueError("A required angle is missing")
    if not (np.all(np.diff(steer[:16]) > 0) and np.all(np.diff(steer[16:]) < 0)):
        raise ValueError("Expected triangular steering for Doppler comparison")
    focus = tx("focus")[:, 0] * wl
    xs, zs = focus*np.sin(steer), focus*np.cos(steer)
    distances = np.hypot(elem - xs[:, None], zs[:, None])
    offsets = distances.min(axis=1)
    err = np.max(np.abs((distances-offsets[:, None])/wl - tx("Delay")))
    if err > 1e-5 or np.any(focus >= 0):
        raise ValueError("Diverging wave model disagrees with TX.Delay")
    return dict(nt=nt, channels=channels, samples=int(ends[0]), steer=steer, select=select,
                elem=elem, xs=xs, zs=zs, offsets=offsets, delay_err_wl=err,
                peak_mm=wl*field(h, "TW/peak")[0], fc=fc, depth=field(h, "P/endDepth")[0]*wl,
                fs=field(h, "Receive/decimSampleRate")[0],
                fd=field(h, "Receive/demodFrequency")[0])


def read_rf(h, m):
    """Read a single contiguous slab because HDF chunks span every frame."""
    c = m["channels"]
    ns, n, nt = m["samples"], len(m["steer"]), m["nt"]
    raw = h[h["RcvData"][0, 0]][:, c[0]:c[-1]+1, :n*ns]
    rf = raw.reshape(nt, len(c), n, ns).transpose(0, 2, 1, 3)
    if not np.all(np.any(rf, axis=(2, 3))):
        raise ValueError("An acquisition contains no data")
    return rf


def order_rf(rf):
    """Infer circular break from weakest normalized inner product. No timestamps."""
    u = rf[:, ::2, ::8, 300:1950].reshape(len(rf), -1).astype(np.float64)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    corr = np.sum(u * np.roll(u, -1, axis=0), axis=1)
    sequence = np.roll(np.arange(len(rf)), -(int(corr.argmin()) + 1))
    return sequence, corr


def grid(depth):
    """Match the authors' polar spacing, keeping only the available depth."""
    with h5py.File(ROOT/'author/data/grid_x.h5') as x, h5py.File(ROOT/'author/data/grid_z.h5') as z:
        xx, zz = x["data"][:]*1000, z["data"][:]*1000
    r, theta = np.hypot(xx[:, 0], zz[:, 0]), np.arctan2(xx[0], zz[0])
    return r[r <= depth], theta


class DAS:
    """Baseband linear interpolation with restoration of propagation phase."""
    def __init__(self, m, x, z, device=DEVICE, edge=0.):
        self.device = device
        self.shape = x.shape
        self.ns = m["samples"]
        self.blocks = []
        def tensor(t):
            return torch.as_tensor(t, dtype=torch.float32, device=device)
        x, z = tensor(x.ravel()), tensor(z.ravel())
        rx = torch.hypot(x[None, :] - tensor(m['elem'])[:, None], z)
        if not 0 <= edge < 1:
            raise ValueError("Edge emphasis must be in [0,1)")
        self.weights = None
        if edge:
            u = tensor(m['elem'])/max(abs(m['elem']))
            gains = 1 - edge*torch.cos(np.pi*u)
            self.weights = (gains/gains.mean())[:, None]
        # FFT analytic signal, then demodulation at the stored receive frequency.
        self.omega = 2*np.pi*m["fd"]/m["fs"]
        self.mix = torch.exp(-1j*self.omega*tensor(np.arange(self.ns)))
        self.hilbert = tensor(np.r_[1., np.full(self.ns//2-1, 2.), 1., np.zeros(self.ns//2-1)])
        for xs, zs, offset in zip(m['xs'], m['zs'], m['offsets']):
            tx = torch.hypot(x-xs, z-zs)-offset
            s = (rx + tx + m['peak_mm'])*(m['fs']/C)
            if s.min() < 0 or s.max() >= self.ns-1:
                raise ValueError("Selected grid lies outside valid RF support")
            idx = torch.floor(s).int()
            # Only fractional phase and integer cycles mod fs/fd need precision.
            rotation = torch.exp(1j*self.omega*s)
            self.blocks.append((idx, s-idx, rotation))

    @torch.no_grad()
    def __call__(self, rf):
        a = torch.as_tensor(rf, device=self.device, dtype=torch.float32)
        base = torch.fft.ifft(torch.fft.fft(a, dim=-1)*self.hilbert, dim=-1)*self.mix
        outputs = []
        for signal, (idx, frac, rot) in zip(base, self.blocks):
            lo = idx.long()
            left, right = signal.gather(1, lo), signal.gather(1, lo+1)
            focused = (left + frac*(right-left))*rot
            if self.weights is not None:
                focused = focused*self.weights
            outputs.append(focused.mean(0))
        return torch.stack(outputs).reshape(len(self.blocks), *self.shape).cpu().numpy()


def doppler_compound(iq, target=23, sigma=(1.5, 1.0)):
    """Phase-only adaptation for 16 increasing and 15 decreasing transmits.

    Opposing angular increments partially cancel steering-related phase.
    No assumption about timing across frames. Do not cross a turnaround.
    """
    if len(iq) != 31:
        raise ValueError("Expected 31 angles")
    def lag(sweep):
        # Return sum of lag-one products and its coherence normalization.
        a, b = sweep[:-1], sweep[1:]
        smooth = lambda x: gaussian_filter(x, sigma)
        cross = smooth((b*a.conj()).mean(axis=0))
        scale = np.sqrt(smooth((abs(a)**2).mean(0))*smooth((abs(b)**2).mean(0)))
        return cross / np.maximum(scale, 1e-12)
    pair = lag(iq[:16]) * lag(iq[16:])
    step = np.angle(pair)/2
    coherence = np.sqrt(abs(pair))
    step[coherence < 0.3] = 0
    delta = np.arange(31, dtype=np.float32) - target
    return (iq * np.exp(-1j*delta[:, None, None]*step)).mean(axis=0), coherence


def check_display(h, m, rf):
    """Check DAS against asynchronous scanner frames on an interior subgrid."""
    img = h[h["ImgData"][0, 0]][:, 0].transpose(0, 2, 1)
    # Original PData spacing and origin in wavelengths from a3_2vFlashAngles.m.
    x, z = np.meshgrid((np.arange(img.shape[2])-img.shape[2]/2)*.875*C/m["fc"],
                       np.arange(img.shape[1])*.5*C/m["fc"])
    use = (img[0] > 0) & (z > 35) & (z < 120)
    use[1::2] = False
    use[:, 1::2] = False
    x, z = x[use][::12], z[use][::12]
    recon = DAS(m, x, z)
    a = np.array([abs(recon(frame).mean(0)) for frame in rf])
    b = img[:, use][:, ::12]
    return np.corrcoef(np.log(np.maximum(np.vstack((a,b)), 1e-6)))[:len(a), len(a):]
