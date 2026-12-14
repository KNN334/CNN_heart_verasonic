"""Paired comparison of the two receive apertures on the same measured frames."""
import numpy as np
from evaluate import Cartesian, save_csv
from resolution_metrics import ROOT, aliases, Texture, metadata, gain_db, ANGLE, BANDS
from tracking import track


def compare(base, edge, label):
    static = metadata(base)['near_static']
    with np.load(base/'dense.npz') as a, np.load(edge/'dense.npz') as b:
        for k in ('slot','radius_mm','theta_rad'):
            np.testing.assert_array_equal(a[k],b[k])
        r,t = a['radius_mm'],a['theta_rad']
        signals = [a['moco31'], b['moco31'], .5*(b['moco31']+b['cf31'])]
    grid = Cartesian(r,t)
    rows = []
    for i,frames in enumerate(zip(*signals)):
        env = [abs(x) for x in frames]
        current = [grid.envelope(f) for f in frames]
        stats = [track(x,y,grid.track_mask,grid.step) for x,y in zip(previous,current)] if i and not static else None
        previous = current
        if stats:
            common = np.logical_and.reduce([np.isfinite(d['ncc']) for d in stats])
        for j,mode in enumerate(('edge','edge_soft'),1):
            quartiles = []
            for lo, hi in BANDS:
                roi = np.ix_((r>=lo)&(r<hi),abs(t)<=ANGLE)
                quartiles.append(gain_db(env[0][roi],env[j][roi]))
            weak,strong = np.mean(quartiles,axis=0)
            row = dict(scan=label,frame=i+1,method=mode,weak_db=weak,strong_db=strong,
                       common_vectors=0,mepd_mm=None,baseline_ncc=None,variant_ncc=None)
            if stats and common.any():
                diff = [stats[0][key][common]-stats[j][key][common] for key in ('dx_mm','dz_mm')]
                row.update(common_vectors=int(common.sum()),mepd_mm=np.hypot(*diff).mean(),
                           baseline_ncc=np.median(stats[0]['ncc'][common]),
                           variant_ncc=np.median(stats[j]['ncc'][common]))
            rows.append(row)
    return rows


def main():
    records = []
    for scan,(label,_) in aliases(ROOT).items():
        records.extend(compare(ROOT/scan,ROOT.parent/'aperture'/scan,label))
        print(label,flush=True)
    if not records:
        raise FileNotFoundError('Run enhance.py with both receive apertures')
    save_csv(ROOT.parent/'aperture'/'paired.csv',records)


if __name__ == '__main__':
    main()
