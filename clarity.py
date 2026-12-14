"""Paired RF texture and deep A4C intensity transitions, without anatomical labels.

Use --roi-config only after inspecting the mean 31-DW images for *your* records.
Sequence aliases are local ordering labels, not portable patient identifiers.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import isotonic_regression

from cine import ROOT, RES, METHODS, records, sources, coords
from device_match import load_device, match_device
from resolution_metrics import Texture, acf_width, BANDS

OUT = RES/'clarity'
LOCAL = ('contrast_db', 'gcnr', 'transition_mm', 'midpoint_mm')
DIST = np.arange(-22, 3.01, .25)
LOW = DIST <= -14
HIGH = DIST >= -3


def save(name, rows):
    if not rows:
        return
    with (OUT/name).open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def roi_grid(config):
    """Parallel lines at signed normal distance DIST from z=b+s*(x+14)."""
    b, s = float(config['depth_mm']), float(config['slope'])
    x, offset = np.meshgrid(np.arange(-22., -5.99, .5), DIST)
    z = b + s*(x+14.) + offset*np.hypot(1., s)
    return x, z


def intersection(profile, y):
    above = np.flatnonzero(profile >= y)
    if not len(above) or above[0] == 0:
        return None
    i = above[0]
    return float(DIST[i-1]+.25*(y-profile[i-1])/(profile[i]-profile[i-1]))


def local_quality(values, peak):
    """Displayed dB, same 60 dB range as the videos, before 8-bit rounding."""
    if peak <= 0 or not np.isfinite(values).all() or values.shape[0] != len(DIST):
        raise ValueError('Invalid patch')
    db = 20*np.log10(np.clip(values/peak, 1.e-3, 1.))
    low, high = db[LOW], db[HIGH]
    h = [np.histogram(samples, bins=32, range=(-60, 0))[0]/samples.size
         for samples in (low, high)]
    sep = 1. - np.minimum(*h).sum()
    start, end = float(np.median(low)), float(np.median(high))
    delta = end - start
    profile = np.median(db, axis=1)
    fit = isotonic_regression(profile).x
    width = middle = None
    if delta >= 6:
        a, m, b = [intersection(fit, start + f*delta) for f in (.2, .5, .8)]
        if None not in (a, m, b):
            width, middle = b-a, m
    return dict(contrast_db=delta, gcnr=sep, transition_mm=width, midpoint_mm=middle)


def tex_quality(texture, r, env):
    residual = texture.residual(env)
    widths = []
    for a,b in BANDS:
        band = (r >= a) & (r < b)
        patch = residual[np.ix_(band, texture.cols)]
        patch -= patch.mean()
        widths.append([acf_width(patch, r[band]*texture.dt),
                       acf_width(patch.T, texture.dr)])
    lat, axial = np.mean(widths, axis=0)
    return dict(lateral_mm=lat, radial_mm=axial)


def process(label, path, config):
    signals = sources(path)
    r, t = signals['comp31'][1]
    # The last CNN row is just beyond 131.6 mm. Trim it for every method.
    r = r[r <= min(grid[0][-1] for _,grid in signals.values())]
    texture = Texture(r,t)
    idx, _ = match_device(path)
    ref = float(signals['comp31'][0].max())
    static = json.loads((path.parent/'metadata.json').read_text('utf8'))['near_static']
    if config:
        x, z = roi_grid(config)
        images, dx, dz = load_device(ROOT/'原始数据'/(path.parent.name+'.mat'))
        peak = float(images.max())
        dev_xy = coords((dz,dx),x,z,True)
        patch_xy = coords((r,t),x,z)
    rows = []
    for method, (env, grid) in signals.items():
        same = np.array_equal(grid[0][:len(r)],r) and np.array_equal(grid[1],t)
        if not same:
            rc = np.meshgrid((r-grid[0][0])/np.diff(grid[0])[0],
                             (t-grid[1][0])/np.diff(grid[1])[0], indexing='ij')
        for i, frame in enumerate(env):
            common = (frame[:len(r)] if same else
                      map_coordinates(frame,rc,order=1,mode='nearest'))
            local = dict.fromkeys(LOCAL)
            if config:
                local = local_quality(map_coordinates(common,patch_xy,order=1),ref)
            rows.append(dict(scan=label,frame=i+1,method=method,
                             near_static=int(static),matched=int(idx[i] >= 0),
                             **tex_quality(texture,r,common),**local))
    if config:
        for i in np.flatnonzero(idx >= 0):
            patch = map_coordinates(images[idx[i]],dev_xy,order=1)
            rows.append(dict(scan=label,frame=i+1,method='device',near_static=int(static),
                             matched=1,lateral_mm=None,radial_mm=None,**local_quality(patch,peak)))
    return rows


def summarize(rows):
    data = []
    for name in ('dynamic','A2C','A4C','matched_A4C'):
        group = [row for row in rows if not row['near_static'] and
                 (name=='dynamic' or row['scan'].startswith(name.split('_')[-1]+'-'))
                 and (name!='matched_A4C' or row['matched'])]
        methods = METHODS + (('device',) if name=='matched_A4C' else ())
        if name.startswith('matched') and not any(r['method']=='device' for r in group):
            continue
        valid = {(r['scan'],r['frame']) for r in group if r['method'] in methods
                 and r['transition_mm'] is not None}
        for m in methods:
            valid &= {(r['scan'],r['frame']) for r in group if r['method']==m
                      and r['transition_mm'] is not None}
        for m in methods:
            seq = [r for r in group if r['method']==m]
            if not seq:
                continue
            labels = sorted(set(r['scan'] for r in seq))
            stats = dict(group=name,method=m,sequences=len(labels),frames=len(seq),
                         valid_transitions=(sum(r['transition_mm'] is not None for r in seq)
                                            if name.endswith('A4C') else None),
                         shared_transitions=len(valid) if name.endswith('A4C') else None)
            for k in ('lateral_mm','radial_mm','contrast_db','gcnr','transition_mm'):
                values = []
                for label in labels:
                    vals = [r[k] for r in seq if r['scan']==label and r[k] is not None
                            and (k!='transition_mm' or (label,r['frame']) in valid)]
                    if vals:
                        values.append(np.mean(vals))
                # Do not silently mix A4C-only local results into 'dynamic'.
                stats[k] = (float(np.mean(values)) if len(values)==len(labels)
                            and (name.endswith('A4C') or k in ('lateral_mm','radial_mm')) else None)
            data.append(stats)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--roi-config',type=Path,
                        help='Manual candidate strips for specified scans, e.g. a4c_roi.json')
    args = parser.parse_args()
    config = json.loads(args.roi_config.read_text('utf-8-sig')) if args.roi_config else {}
    files = dict(records())
    if not files or not set(config).issubset(files):
        raise ValueError('Check available reconstructions and ROI aliases')
    rows = []
    OUT.mkdir(parents=True,exist_ok=True)
    for label,path in files.items():
        rows.extend(process(label,path,config.get(label)))
        print(label,flush=True)
    save('clarity_frames.csv',rows)
    save('clarity_summary.csv',summarize(rows))


if __name__ == '__main__':
    main()
