"""Direct fine-grid DAS and coherence-weighted compounding of measured RF.

Output is local only. The conventional and phase-corrected reconstructions
are kept alongside the weighted image so attenuation can be inspected.
"""
import argparse
import json
import time

import h5py
import numpy as np
import torch

from beamform import ROOT, DAS, metadata, read_rf, order_rf, doppler_compound

OUT = ROOT / 'results' / 'resolution'
METHODS = ('standard', 'comp31', 'moco31', 'cf31')


def coherent_weight(mean, power):
    """Square root of the angular coherence factor after phase correction."""
    cf = np.divide(abs(mean)**2, power, out=np.zeros_like(power), where=power > 0)
    return mean * np.sqrt(np.clip(cf, 0., 1.))


def dense_grid(depth):
    # Cover the existing sector. Step is about one quarter of the demo
    # radial sampling and one half of the demo angular sampling.
    return (np.arange(10., min(depth, 131.6)+1e-6, .1),
            np.deg2rad(np.linspace(-37.5, 37.5, 320)))


def reconstruct(rf, params, slots, radius, angle, block_rows=96, edge=0.):
    """Cache propagation delays by slab. Phase smoothing follows assembly."""
    n = len(slots)
    shape = (n, len(radius), len(angle))
    output = {k: np.empty(shape, np.complex64) for k in METHODS}
    sigma = (1.5*.39618821064/np.diff(radius)[0],
             np.deg2rad(75/159)/np.diff(angle)[0])
    # scipy Gaussian filtering uses support +/- round(4*sigma) by default.
    halo = int(np.ceil(4*sigma[0]))+1
    for start in range(0, len(radius), block_rows):
        end = min(start+block_rows, len(radius))
        lo, hi = max(start-halo, 0), min(end+halo, len(radius))
        crop = slice(start-lo, end-lo)
        r = radius[lo:hi, None]
        das = DAS(params, r*np.sin(angle), r*np.cos(angle), edge=edge)
        for t, slot in enumerate(slots):
            iq = das(rf[slot])
            phase, _ = doppler_compound(iq, int(params['select'][1]), sigma=sigma)
            core = iq[:, crop]
            corrected = phase[crop]
            output['standard'][t, start:end] = core[params['select']].mean(0)
            output['comp31'][t, start:end] = core.mean(0)
            output['moco31'][t, start:end] = corrected
            output['cf31'][t, start:end] = coherent_weight(corrected, (abs(core)**2).mean(0))
        del das
    return output


def run(path, block_rows=96, edge=0.):
    start = time.perf_counter()
    dest = (OUT if not edge else OUT.parent/'aperture')/path.stem
    dest.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'r') as f:
        params = metadata(f)
        rf = read_rf(f, params)
    slots, corr = order_rf(rf)
    radius, theta = dense_grid(params['depth'])
    info = dict(near_static=bool(corr.min() > .999), rf_slot_order_inferred=(slots+1).tolist(),
                radial_samples=len(radius), angular_samples=len(theta), reference_event=24)
    print(path.stem, len(slots), len(radius), len(theta), flush=True)
    info['edge'] = edge
    output = reconstruct(rf, params, slots, radius, theta, block_rows, edge)
    for k, a in output.items():
        if not np.isfinite(a).all() or not np.all(np.any(a, axis=(1, 2))):
            raise ValueError(f'Invalid {k} result')
    with (dest/'dense.part').open('wb') as f:
        np.savez(f, slot=slots+1, radius_mm=radius, theta_rad=theta, **output)
    (dest/'dense.part').replace(dest/'dense.npz')
    (dest/'settings.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    print('Saved',path.stem,round(time.perf_counter()-start,1),'s',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pattern', default='*.mat')
    parser.add_argument('--block-rows', type=int, default=96)
    parser.add_argument('--resume', action='store_true', help='Skip completed local scans')
    parser.add_argument('--edge', action='store_true', help='Test receive edge weighting in results/aperture')
    args = parser.parse_args()
    paths = sorted((ROOT/'原始数据').glob(args.pattern), key=lambda p: ('A4C' not in p.stem,p.name))
    if not paths or args.block_rows <= 0:
        parser.error('Need matching MAT files and a positive block size')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    for source in paths:
        root = OUT.parent/'aperture' if args.edge else OUT
        if args.resume and all((root/source.stem/f).exists() for f in ('dense.npz','settings.json')):
            continue
        run(source, args.block_rows, .5 if args.edge else 0.)
