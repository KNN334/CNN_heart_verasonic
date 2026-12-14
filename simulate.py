"""CAMUS A4C -> moving 3-DW IQ and frozen 31-DW IQ using PyMUST SIMUS.

Run with Python 3.12. See simulation.md for the approximations and units.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from threadpoolctl import threadpool_limits

from camus_io import load_case

ROOT = Path(__file__).resolve().parent
WHEEL = ROOT / 'vendor' / 'pymust-0.1.9-py3-none-any.whl'
WHEEL_HASH = '9151727ae9a61d14fc3f2577192b09f2da1c7fd2e0e14f5300cd8d1597cf3392'
if hashlib.sha256(WHEEL.read_bytes()).hexdigest() != WHEEL_HASH:
    raise ValueError('Unexpected PyMUST wheel digest')
sys.path.insert(0, str(WHEEL))
if not hasattr(np, 'concat'):
    np.concat = np.concatenate  # PyMUST uses the NumPy 2 spelling
with warnings.catch_warnings():
    warnings.simplefilter('ignore', SyntaxWarning)
    import pymust as pm

C, FC, FS, PRF = 1540., 3e6, 12e6, 3850.
WAVELENGTH = C * 1000 / FC  # mm
TILTS = np.linspace(-20., 20., 31)
DR = (168.081 - 10) / 399
DTH = np.deg2rad(75. / 159)


def probe(tilt):
    p = pm.getparam('P4-2v')
    p.fc, p.fs, p.c, p.bandwidth = FC, FS, C, 200/3
    p.pitch, p.width, p.kerf = 0.3e-3, 0.25e-3, 0.05e-3
    delays = pm.txdelay(p, np.deg2rad(float(tilt)), np.deg2rad(90.))
    return p, delays


def image_dw(points, rc, xx, zz, tilt, chunk=12000):
    """Coordinates in mm, one transmit, sum channel RF before demodulation."""
    p, delays = probe(tilt)
    xy = np.asarray(points, float) / 1000
    if not (len(xy) == len(rc) and np.isfinite(xy).all() and np.all(xy[:, 1] > 0)):
        raise ValueError('Invalid scatterer map')
    if not np.isfinite(rc).all() or not np.any(rc):
        raise ValueError('No finite nonzero scatterer amplitudes')
    # A common zero-reflectivity point fixes SIMUS frequency spacing across
    # submaps. Its distance exceeds all source-to-receiver distances in use.
    end = max(np.hypot(abs(xy[:, 0]) + .010, xy[:, 1]).max(),
              np.hypot(abs(xx) + 10, zz).max()/1000) + .001
    signal = None
    for start in range(0, len(rc), chunk):
        s = slice(start, start + chunk)
        if not np.any(rc[s]):
            continue
        x, z = xy[s].T
        rf, _ = pm.simus(np.r_[x, 0.], np.r_[z, end], np.r_[rc[s], 0.], delays, p)
        if signal is None:
            signal = rf
        else:
            signal += rf
    iq = pm.rf2iq(signal, p)
    # Bound sparse-matrix peak memory on large sector grids.
    out = np.empty(xx.shape, 'complex64')
    vector = iq.ravel(order='F')
    for i in range(0, len(xx), 48):
        rows = slice(i, i+48)
        matrix = pm.dasmtx(iq, xx[rows]/1000, zz[rows]/1000, delays, p)
        out[rows] = (matrix @ vector).reshape(xx[rows].shape, order='F')
    if not np.isfinite(out).all() or not np.any(out):
        raise ValueError('Invalid beamformed signal')
    return out


def sample(image, points, sx, sz, order=1):
    """Local probe coordinates, sector apex at top centre of CAMUS frame."""
    x, z = points.T
    return map_coordinates(image, [z/sz, x/sx+(image.shape[1]-1)/2],
                           order=order, mode='constant', cval=0., output=float)


def contours(mask, sx, sz, n=360):
    """Endocardial and epicardial nodes on rays from the LV centroid."""
    rows, cols = np.nonzero(mask == 1)
    if not len(rows) or not (mask == 2).any():
        raise ValueError('Missing left ventricle or myocardium in endpoint mask')
    center = np.array([(cols.mean() - (mask.shape[1]-1)/2)*sx, rows.mean()*sz])
    theta = 2*np.pi*np.arange(n)/n
    step = min(sx, sz)/2
    r = np.arange(0, np.hypot(mask.shape[1]*sx, mask.shape[0]*sz), step)
    direction = np.stack([np.sin(theta), -np.cos(theta)], axis=1)
    rays = center + direction[:, None, :]*r[None, :, None]
    labels = sample(mask, rays.reshape(-1, 2), sx, sz, 0).reshape(n, -1)
    wall = labels == 2
    inner = wall.argmax(1)*step
    outer = (len(r)-1-wall[:, ::-1].argmax(1))*step
    good = wall.any(1) & (outer > inner)
    if good.sum() < n/3:
        raise ValueError('Insufficient radial coverage of LV myocardium')
    # Interpolate the open base for numerical continuity only. Actual
    # membership in the initial myocardium always uses the segmentation.
    nodes = np.stack([np.interp(theta, theta[good], a[good], period=2*np.pi)
                      for a in (inner, outer)])
    return center, gaussian_filter1d(nodes, 2., axis=1, mode='wrap')


def displacement(points, initial, final):
    """Transfer each point by its fractional depth across the LV wall."""
    c0, radii0 = initial
    c1, radii1 = final
    x, z = (points-c0).T
    angle = np.arctan2(x, -z)
    nodes = 2*np.pi*np.arange(radii0.shape[1])/radii0.shape[1]
    def at(radii):
        return [np.interp(angle, nodes, row, period=2*np.pi) for row in radii]
    a, b = at(radii0)
    u, v = at(radii1)
    weight = np.clip((np.hypot(x, z)-a)/np.maximum(b-a, 1e-6), 0., 1.)
    shift = (u-a)*(1-weight) + (v-b)*weight
    return c1-c0 + np.stack([np.sin(angle), -np.cos(angle)], axis=1)*shift[:, None]


def region(mask, sx, sz, mode):
    if mode == 'sector':
        radius = np.arange(480)*DR + 10.
        theta = np.linspace(-37.5, 37.5, 160)*np.pi/180
        return radius, theta, (0., min(200., mask.shape[0]*sz), *theta[[0, -1]])
    # Fixed-size polar crop around a shallow, fully labelled LV wall point.
    rows, cols = np.nonzero(mask == 2)
    x, z = (cols - (mask.shape[1]-1)/2)*sx, rows*sz
    r, th = np.hypot(x, z), np.arctan2(x, z)
    keep = (r > 19) & (np.abs(th) < np.deg2rad(28))
    if not keep.any():
        raise ValueError('No shallow wall inside the imaging sector')
    idx = np.flatnonzero(keep)[np.argmin(np.abs(r[keep]-np.percentile(r[keep], 8)))]
    radius = r[idx] + (np.arange(32)-15.5)*DR
    theta = th[idx] + (np.arange(32)-15.5)*DTH
    return radius, theta, (radius[0]-2, radius[-1]+2, theta[0]-4*DTH, theta[-1]+4*DTH)


def make_scene(images, labels, sx, sz, mode, seed, gamma, density):
    if images.min() < 0 or images.max() > 255 or images.max() <= 1:
        raise ValueError('CAMUS template must use the 0 to 255 intensity scale')
    if len(images) < 2 or len(labels) != len(images):
        raise ValueError('Need aligned sequence and two endpoint masks')
    labelled = np.flatnonzero((labels==2).any(axis=(1, 2)))
    if len(labelled) < 2 or labelled[0] != 0 or labelled[-1] != len(images)-1:
        raise ValueError('Both endpoint masks are required')
    meshes = {int(i): contours(labels[i], sx, sz) for i in labelled}
    radius, theta, (lo, hi, left, right) = region(labels[0], sx, sz, mode)
    rng = np.random.default_rng(seed)
    count = round(.5*(hi**2-lo**2)*(right-left)*density/WAVELENGTH**2)
    rr = np.sqrt(rng.uniform(lo**2, hi**2, size=count))
    tt = rng.uniform(left, right, size=count)
    points = np.stack([rr*np.sin(tt), rr*np.cos(tt)], axis=1)
    wall = sample(labels[0], points, sx, sz, 0) == 2
    if not wall.any():
        raise ValueError('No myocardial scatterers, check spacing and density')
    normal = rng.normal(size=count)
    scale = (sample(images[0], points, sx, sz)/255.)**(1/gamma)
    return dict(radius_mm=radius, theta_rad=theta, initial_mm=points, meshes=meshes,
                wall=wall, normal=normal, initial_rc=scale*normal)


def positions(scene, frame):
    """Interpolate missing frames and extrapolate by at most one transmit."""
    meshes = scene['meshes']
    keys = sorted(meshes)
    i = int(np.clip(np.searchsorted(keys, frame), 1, len(keys)-1))
    lo, hi = keys[i-1:i+1]
    weight = (frame-lo)/(hi-lo)
    result = scene['initial_mm'].copy()
    wall = scene['wall']
    start = result[wall]
    for k, w in ((lo, 1-weight), (hi, weight)):
        if w and k:
            result[wall] += w*displacement(start, meshes[0], meshes[k])
    return result


def render_pair(scene, image, sx, sz, frame, total, fps, gamma, render=image_dw):
    """Interpolate myocardial motion at each transmission, preserving RC."""
    points = scene['initial_mm']
    radius, theta = scene['radius_mm'], scene['theta_rad']
    xx = radius[:, None]*np.sin(theta)
    zz = radius[:, None]*np.cos(theta)
    rc = scene['normal']*(sample(image, points, sx, sz)/255.)**(1/gamma)
    wall = scene['wall']
    rc[wall] = scene['initial_rc'][wall]
    frozen = positions(scene, frame)
    previous = positions(scene, frame-fps/PRF)
    following = positions(scene, frame+fps/PRF)
    # Middle transmission coincides with the reference. One PRF step of
    # linear extrapolation is used at either endpoint of the half sequence.
    target = np.zeros(xx.shape, np.complex128)
    x = np.empty((3, *xx.shape), np.complex64)
    for j, tilt in enumerate(TILTS):
        one = render(frozen, rc, xx, zz, tilt)
        target += one
        if j == 15:
            x[1] = one
    x[0] = render(previous, rc, xx, zz, -20.)
    x[2] = render(following, rc, xx, zz, 20.)
    step = np.stack([(previous-frozen)[wall], (following-frozen)[wall]])
    motion = (positions(scene, frame+1)-frozen)[wall] if frame < total-1 else np.empty((0,2))
    return dict(x=x, y=(target/31).astype(np.complex64),
                reference_positions_mm=frozen[wall], step_mm=step,
                frame_displacement_mm=motion, myocardial_rc=rc[wall],
                radius_mm=radius, theta_rad=theta)


def split_for(case, total):
    # Disjoint by case even when the simulation is resumed in separate runs.
    if total < 3 or not 1 <= case <= total:
        raise ValueError('Need at least three cases, numbered 1 through total')
    n = max(1, round(.2*total))
    return 'train' if case <= total-2*n else ('val' if case <= total-n else 'test')


def simulate_case(case, root, out, total, frames, mode, seed, gamma, density, fps):
    name = f'patient{case:04d}'
    images, labels, sx, sz, info = load_case(root/name)
    folder = out / split_for(case, total) / name
    folder.mkdir(parents=True, exist_ok=True)
    interval = info.get('frame_interval_s')
    if not interval and float(info.get('FrameRate', 0)) > 0:
        interval = 1/float(info['FrameRate'])
    rate = 1/interval if interval else fps
    selected = range(len(images)) if frames == 0 else range(min(frames, len(images)))
    scene = make_scene(images, labels, sx, sz, mode, seed+case, gamma, density)
    meta = dict(case=name, mode=mode, seed=seed+case, gamma=gamma,
                scatterers_per_wavelength_squared=density,
                scatterers=len(scene['wall']), myocardial_scatterers=int(scene['wall'].sum()),
                spacing_mm=[sx, sz], fps=rate, assumed_fps=interval is None, prf=PRF,
                source_frames=len(images), labelled_frames=info['labelled_frames'],
                motion='radial LV meshes on labelled frames, linear time interpolation',
                case_count_for_split=total, pymust_sha256=WHEEL_HASH)
    path = folder/'settings.json'
    if path.exists() and json.loads(path.read_text(encoding='utf8')) != meta:
        raise ValueError(f'Incompatible simulation settings in {folder}')
    path.write_text(json.dumps(meta, indent=2), encoding='utf8')
    print(name, 'scatterers', meta['scatterers'], 'myocardial', meta['myocardial_scatterers'],
          'fps', rate, flush=True)
    for frame in selected:
        dest = folder/f'{frame+1:04d}.npz'
        if dest.exists():
            with np.load(dest) as prior:
                if not all(np.isfinite(prior[k]).all() for k in ('x','y')):
                    raise ValueError(f'Invalid saved pair {dest}')
            continue
        t = time.perf_counter()
        pair = render_pair(scene, images[frame], sx, sz, frame, len(images), rate, gamma)
        with dest.with_suffix('.part').open('wb') as f:
            np.savez_compressed(f, frame=frame+1, **pair)
        dest.with_suffix('.part').replace(dest)
        print(dest, round(time.perf_counter()-t, 2), 's', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT/'datasets'/'camus')
    parser.add_argument('--out', type=Path, default=ROOT/'simulated_iq')
    parser.add_argument('--total', type=int, default=5, help='case count defining the split')
    parser.add_argument('--workers', type=int, default=1, help='parallel case workers')
    parser.add_argument('--cases', nargs='+', type=int, help='subset of 1..total to process')
    parser.add_argument('--frames', type=int, default=2, help='first N frames per case, 0 for all')
    parser.add_argument('--mode', choices=('patch','sector'), default='patch')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gamma', type=float, default=.5)
    parser.add_argument('--density', type=float, default=10.)
    parser.add_argument('--fps', type=float, default=50., help='fallback for missing cine timing')
    args = vars(parser.parse_args())
    if min(args['gamma'], args['density'], args['fps']) <= 0 or args['frames'] < 0:
        parser.error('gamma, density and fps must be positive and frames nonnegative')
    cases = args.pop('cases') or range(1, args['total']+1)
    workers = args.pop('workers')
    if workers <= 0 or len(set(cases)) != len(cases):
        parser.error('Set positive workers and specify each case only once')
    if workers == 1:
        for case in cases:
            run_case(case, args)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(run_case, case, args): case for case in cases}
            failures = {}
            for job in as_completed(jobs):
                try:
                    job.result()
                except Exception as e:
                    failures[jobs[job]] = str(e)
                    print('Error in case', jobs[job], e, flush=True)
            if failures:
                raise RuntimeError(f'Failed cases: {failures}')


def run_case(case, args):
    with threadpool_limits(1):
        simulate_case(case, **args)


if __name__ == '__main__':
    main()
