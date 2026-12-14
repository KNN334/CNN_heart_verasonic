"""Process scans offline, keeping MATLAB slot numbers and derived IQ arrays."""
import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np

from beamform import ROOT, DAS, check_display, doppler_compound, grid, metadata, order_rf, read_rf
from inference import Reconstructor

OUT = ROOT / "results"


def process(path, net):
    t = time.perf_counter()
    out = OUT / path.stem
    out.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'r') as h:
        m = metadata(h)
        rf = read_rf(h, m)
        slots, corr = order_rf(rf)
        cc = check_display(h, m, rf)
    radius, angle = grid(m['depth'])
    das = DAS(m, radius[:, None]*np.sin(angle), radius[:, None]*np.cos(angle))
    n = m["nt"]
    selected = m["select"]
    print(path.stem, 'slots start at', slots[0]+1, 'min CC', round(corr.min(), 5),
          'display CC', round(cc.max(), 4), flush=True)
    arrays = {k: np.empty((n,len(radius),len(angle)), np.complex64)
              for k in ('standard', 'cnn', 'comp31', 'moco31')}
    input_iq = np.empty((n,3,len(radius),len(angle)), np.complex64)
    phase_fraction = []
    for k, i in enumerate(slots):
        iq = das(rf[i])
        input_iq[k] = iq[selected]
        arrays['standard'][k] = input_iq[k].mean(0)
        arrays['comp31'][k] = iq.mean(0)
        arrays['moco31'][k], coherence = doppler_compound(iq, int(selected[1]))
        phase_fraction.append(float(np.mean(coherence >= .3)))
        arrays['cnn'][k] = net.predict(input_iq[k])
        if not all(np.isfinite(v[k]).all() and np.any(v[k]) for v in arrays.values()):
            raise ValueError(f"Invalid IQ in RF slot {i+1}")
    # The reconstruction contains no saved display frames. Only correlations
    # against scanner frames are kept as a check on geometry and timing.
    np.savez(out/'iq.npz', radius_mm=radius, theta_rad=angle,
             slot=slots+1, input_iq=input_iq, display_corr=cc, **arrays)
    meta = dict(source=path.name, rf_shape_tacn=list(rf.shape), fc_mhz=m['fc'],
                fs_mhz=m['fs'], demod_mhz=m['fd'], pitch_mm=float(np.diff(m['elem']).mean()),
                channel_range=[int(m['channels'][0]+1), int(m['channels'][-1]+1)],
                peak_mm=m["peak_mm"], delay_max_error_wavelength=m["delay_err_wl"],
                tx_degrees=np.degrees(m["steer"]).round(5).tolist(),
                input_events=(selected+1).tolist(), rf_slot_order_inferred=(slots+1).tolist(),
                adjacent_rf_cosine_by_slot=corr.tolist(),
                gap_between_two_smallest_correlations=float(np.diff(np.sort(corr)[:2])[0]),
                near_static=bool(corr.min() > .999),
                fraction_at_16384=float(sum(np.count_nonzero(np.abs(a)>=16384) for a in rf)/rf.size),
                best_log_image_correlation=float(cc.max()),
                slots_of_best_match=[int(i+1) for i in np.unravel_index(cc.argmax(), cc.shape)],
                phase_correction_fraction=phase_fraction,
                seconds=time.perf_counter()-t)
    (out/'metadata.json').write_text(json.dumps(meta, indent=2, allow_nan=False), encoding='utf8')
    print('Saved', path.stem, round(meta['seconds'], 1), 'seconds', flush=True)


def main(pattern='*.mat'):
    paths = sorted((ROOT / '原始数据').glob(pattern), key=lambda p: ('A4C' not in p.stem, p.name))
    if not paths:
        raise FileNotFoundError(pattern)
    net = Reconstructor()
    for path in paths:
        process(path, net)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pattern', default='*.mat')
    main(parser.parse_args().pattern)
