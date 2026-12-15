"""Complete sequences on a fixed DAS scale. No selection on incomplete methods."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from . import PROTOCOL_VERSION
from .describe import write_csv
from .display import sequence_reference, export, bmode
from .metrics import sharpness, stability


def evaluate(base, render=True):
    run = json.loads((base / 'stage2_raw/run.json').read_text())
    meta = run['metadata']
    methods = run['methods']
    if run['protocol'] != PROTOCOL_VERSION or run['frame_limit'] or 'DAS' not in methods:
        raise ValueError('Expected full current protocol with DAS')
    src = base / 'stage3_scanconv'
    names = [f'frame_{i+1:04d}.mat' for i in range(meta['frames'])]
    for method in methods:
        if sorted(f.name for f in (src / method).glob('frame_*.mat')) != names:
            raise ValueError('Missing or extra frames in ' + str(src / method))
    ref = sequence_reference([src / 'DAS' / n for n in names])
    rows, summary = [], []
    grid = None
    for method in methods:
        measurements = []
        for i, name in enumerate(names, 1):
            d = loadmat(src / method / name, squeeze_me=True)
            if (d['frame'], d['method'], d['input_sha256'], d['protocol']) != (
                    i, method, meta['input_sha256'], run['protocol']):
                raise ValueError('Frame provenance mismatch')
            coords = [d[k] for k in ('x_mm', 'z_mm', 'valid')]
            if grid is None:
                grid = coords
            if any(not np.array_equal(a, b) for a, b in zip(grid, coords)):
                raise ValueError('Inconsistent support or grid')
            if not np.isfinite(d['envelope']).all() or np.any(d['envelope'] < 0):
                raise ValueError('Invalid linear envelope')
            image = bmode(d['envelope'], ref)[1]
            stats = sharpness(image, *coords)
            row = dict(view=base.parent.name, case=base.name, method=method, frame=i,
                       reference=ref, floor_fraction=float(np.mean(image[coords[2].astype(bool)] == 0)),
                       **{k: v for k,v in stats.items() if v is not None})
            measurements.append(row)
        rows.extend(measurements)
        for key in ('lateral_sharpness_per_mm','axial_sharpness_per_mm','floor_fraction'):
            summary.append(dict(view=base.parent.name, case=base.name, method=method,
                                metric=key, **stability([r[key] for r in measurements])))
        if render:
            export(src / method, base / 'stage4_bmode' / method, ref, 'shared_DAS_sequence_99.5_percentile')
    out = base / 'stage1_beamform'
    out.mkdir(exist_ok=True)
    write_csv(out / 'metrics.csv', rows)
    write_csv(out / 'stability.csv', summary)
    print(base.name, ref, flush=True)
    return rows, summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--metrics-only', action='store_true')
    args = parser.parse_args()
    bases = sorted(p.parent.parent for p in args.root.glob('*/*/stage2_raw/run.json'))
    if not bases:
        raise FileNotFoundError('No full-angle runs')
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(evaluate, bases, [not args.metrics_only] * len(bases)))
    for i, key in enumerate(('metrics','stability')):
        write_csv(args.root / (key + '.csv'), [r for pair in results for r in pair[i]])
