"""Scan conversion, local agreement and speckle tracking, never velocity estimation."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.io import savemat
from skimage.metrics import structural_similarity

from inference import bmode
from tracking import track

OUT = Path(__file__).resolve().parent/'results'
STEP = .4
METHODS = ('standard', 'cnn', 'comp31', 'moco31')


class Cartesian:
    """Polar to Cartesian by bilinear interpolation of the linear envelope."""
    def __init__(self, radius, angles):
        self.step = STEP
        half = int(np.ceil(radius[-1]*np.sin(angles[-1])/STEP))
        self.x = np.arange(-half, half+1)*STEP
        self.z = np.arange(int(np.ceil(radius[-1]/STEP))+1)*STEP
        x, z = np.meshgrid(self.x, self.z)
        r, a = np.hypot(x, z), np.arctan2(x, z)
        self.coords = np.array([(r-radius[0])/(radius[1]-radius[0]),
                                (a-angles[0])/(angles[1]-angles[0])])
        self.mask = (r >= radius[0]) & (r <= radius[-1]) & (a >= angles[0]) & (a <= angles[-1])
        # Omit the near field for tracking because the raw records have clipping.
        self.track_mask = self.mask & (r >= 35)

    def envelope(self, iq):
        return map_coordinates(np.abs(iq), self.coords, order=1, mode='nearest')*self.mask


def save_csv(path, data):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)


def compare(a, b):
    return structural_similarity(bmode(a), bmode(b), win_size=7, data_range=255)


def evaluate(folder):
    meta = json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
    with np.load(folder/'iq.npz') as iq:
        grid = Cartesian(iq['radius_mm'], iq['theta_rad'])
        slots = iq['slot']
        seqs = {k: iq[k] for k in METHODS}
        mat = dict(radius_mm=iq['radius_mm'], theta_rad=iq['theta_rad'],
                   rf_slot=slots, x_axis_mm=grid.x, z_axis_mm=grid.z,
                   input_events=np.asarray(meta['input_events']),
                   input_iq=iq['input_iq'].transpose(2,3,1,0))
    n = len(slots)
    rows = [dict(frame=i+1, rf_slot=int(slots[i])) for i in range(n)]
    motion = dict()
    for method, seq in seqs.items():
        mat[method] = seq.transpose(1,2,0)
        previous = None
        vectors = []
        for i, frame in enumerate(seq):
            if method != 'moco31':
                rows[i][method+'_ssim_vs_moco31'] = compare(frame, seqs['moco31'][i])
            if method in ('standard', 'cnn'):
                rows[i][method+'_ssim_vs_comp31'] = compare(frame, seqs['comp31'][i])
            if meta['near_static']:
                continue
            env = grid.envelope(frame)
            if i:
                v = track(previous, env, grid.track_mask, STEP)
                vectors.append(v)
            previous = env
        if vectors:
            motion['x_mm'] = grid.x[vectors[0]['x_px']]
            motion['z_mm'] = grid.z[vectors[0]['z_px']]
            for key in ('dx_mm','dz_mm','ncc'):
                motion[method+'_'+key] = np.stack([v[key] for v in vectors])
    save_csv(folder/'frames.csv', rows)
    summary = dict(scan=folder.name, view=folder.name.split('_')[-1],
                   frames=n, near_static=meta['near_static'], first_slot=int(slots[0]),
                   min_rf_cosine=min(meta['adjacent_rf_cosine_by_slot']),
                   best_log_image_corr=meta['best_log_image_correlation'],
                   rf_at_limit_fraction=meta['fraction_at_16384'])
    for key in rows[0]:
        if 'ssim' in key:
            summary[key] = np.mean([row[key] for row in rows])
    pairs = []
    if motion:
        valid = np.logical_and.reduce([np.isfinite(motion[m+'_ncc']) for m in METHODS])
        motion['common_valid'] = valid
        for i in range(n-1):
            use = valid[i]
            row = dict(frame_from=i+1, frame_to=i+2, rf_slot_from=slots[i], rf_slot_to=slots[i+1],
                       common_vectors=int(use.sum()))
            if not use.any():
                raise ValueError(f'No reliable common vectors for {folder.name} pair {i+1}')
            for m in METHODS:
                row[m+'_vectors'] = np.isfinite(motion[m+'_ncc'][i]).sum()
                row[m+'_median_ncc_common'] = np.median(motion[m+'_ncc'][i][use])
            for m in ('standard','cnn'):
                for ref in ('moco31','comp31'):
                    diff = [motion[m+'_'+axis+'_mm'][i][use]-motion[ref+'_'+axis+'_mm'][i][use]
                            for axis in ('dx','dz')]
                    row[m+'_mepd_mm_vs_'+ref] = np.hypot(*diff).mean()
            pairs.append(row)
        np.savez_compressed(folder/'motion.npz', **motion)
        save_csv(folder/'pairs.csv', pairs)
        for name, array in motion.items():
            mat[name] = array.transpose(1,2,0) if array.ndim == 3 else array
    summary['pairs'] = len(pairs)
    summary['mean_common_vectors'] = np.mean([r['common_vectors'] for r in pairs]) if pairs else None
    for m in ('standard','cnn'):
        for ref in ('moco31','comp31'):
            key = m+'_mepd_mm_vs_'+ref
            summary[key] = np.mean([r[key] for r in pairs]) if pairs else None
    savemat(folder/'reconstruction.mat', mat, long_field_names=True)
    summary = {k: (v.item() if isinstance(v, np.generic) else v) for k,v in summary.items()}
    (folder/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False),encoding='utf8')
    print(folder.name, len(pairs), 'pairs, SSIM vs MoCo31',
          *[round(summary[m+'_ssim_vs_moco31'], 4) for m in ('standard','cnn')], flush=True)
    return summary


def main(pattern='*'):
    results = [evaluate(f.parent) for f in sorted(OUT.glob(pattern+'/metadata.json'))]
    if not results:
        raise FileNotFoundError("No completed reconstructions")
    if pattern == '*':
        save_csv(OUT/'summary.csv', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pattern', default='*')
    main(parser.parse_args().pattern)
