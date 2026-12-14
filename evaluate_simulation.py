"""Verify CAMUS pairs and evaluate a saved patch model on held-out cases."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from skimage.metrics import peak_signal_noise_ratio
import torch

from evaluate import compare, save_csv
from inference import bmode
from tracking import track
from train import CardiacCNN, split_data

STEP = .10  # mm, accommodates both tracking passes inside a small polar patch


def paired_difference(rows, key):
    """Exploratory paired bootstrap. Never treat adjacent frames as independent."""
    groups = {}
    for row in rows:
        groups.setdefault(row['case'], []).append(row['cnn_'+key]-row['standard_'+key])
    if len(groups) < 2:
        return None
    delta = np.array([np.mean(group) for group in groups.values()])
    draws = np.random.default_rng(42).choice(delta, size=(20000, len(delta))).mean(1)
    return dict(cases=len(groups), mean=float(delta.mean()),
                improved_cases=int(np.sum(delta > 0 if key in ('psnr_db','ssim') else delta < 0)),
                percentile_95=np.percentile(draws, [2.5, 97.5]).tolist())


def audit_pairs(root, frames_per_case=2):
    """Verify split, IQ, frozen-time trajectories and constant myocardial RC."""
    datasets, cases = split_data(root)
    total = sum(map(len, cases.values()))
    n = max(1, round(.2*total))
    order = [f'patient{i:04d}' for i in range(1, total+1)]
    if cases != dict(train=order[:-2*n], val=order[-2*n:-n], test=order[-n:]):
        raise ValueError('Incomplete or noncanonical CAMUS case split')
    steps, count = [], 0
    for split, ids in cases.items():
        for case in ids:
            folder = root/split/case
            cfg = json.loads((folder/'settings.json').read_text(encoding='utf8'))
            if cfg['case_count_for_split'] != total or cfg['case'] != case or cfg['assumed_fps']:
                raise ValueError(f'Invalid case or cine timing for {case}')
            paths = sorted(folder.glob('*.npz'))
            if len(paths) != (frames_per_case or cfg['source_frames']):
                raise ValueError(f'Unexpected frame count in {case}')
            for i, path in enumerate(paths):
                with np.load(path) as pair:
                    x, y = pair['x'], pair['y']
                    if (int(pair['frame']) != i+1 or x.shape != (3, *y.shape) or
                            any(a.dtype != np.complex64 or not np.isfinite(a).all()
                                or not np.any(a.imag) for a in (x, y))):
                        raise ValueError(f'Invalid IQ pair {path}')
                    pos = pair['reference_positions_mm']
                    step = pair['step_mm']
                    if i:
                        np.testing.assert_allclose(pos, next_pos, atol=1e-8)
                        np.testing.assert_allclose(step[0], -previous_step, atol=1e-8)
                        np.testing.assert_array_equal(rc, pair['myocardial_rc'])
                    rc = pair['myocardial_rc']
                    if i+1 < cfg['source_frames']:
                        next_pos = pos + pair['frame_displacement_mm']
                        previous_step = step[1]
                        np.testing.assert_allclose(previous_step, (next_pos-pos)*cfg['fps']/cfg['prf'],
                                                   atol=1e-8)
                    steps.append(float(np.linalg.norm(step, axis=2).mean()))
                    count += 1
    return dict(cases={k: len(v) for k,v in cases.items()},
                frames={k: len(v) for k,v in datasets.items()}, pairs_of_iq=count,
                mean_myocardial_step_mm=float(np.mean(steps)), rc_constant=True,
                consecutive_positions_and_prf_checked=True)


def movement(a, b, pair, export=None):
    """Rotate to local Cartesian patch coordinates, then restore global x,z."""
    radius, theta = pair['radius_mm'], pair['theta_rad']
    angle = theta.mean()
    near, far = radius[[0, -1]]
    width = int(np.ceil(far*np.sin(np.ptp(theta)/2)/STEP))
    u, v = np.meshgrid(np.arange(-width, width+1)*STEP,
                       np.arange(near*np.cos(np.ptp(theta)/2), far, STEP))
    r, t = np.hypot(u, v), np.arctan2(u, v)+angle
    coords = np.array([(r-near)/(radius[1]-near), (t-theta[0])/(theta[1]-theta[0])])
    valid = (r >= near) & (r <= far) & (t >= theta[0]) & (t <= theta[-1])
    def env(frame):
        return map_coordinates(np.abs(frame), coords, order=1, mode='constant')
    ss, cs = np.sin(angle), np.cos(angle)
    estimates = {}
    for method in a:
        vec = track(env(a[method]), env(b[method]), valid, STEP)
        du, dv = vec['dx_mm'], vec['dz_mm']
        estimates[method] = np.stack([cs*du+ss*dv, -ss*du+cs*dv], axis=-1)
    idx = vec['z_px'], vec['x_px']
    loc = np.stack([(cs*u+ss*v)[idx], (-ss*u+cs*v)[idx]], axis=-1)
    if len(pair['reference_positions_mm']) < 12:
        return 0, {name: np.array([]) for name in estimates}
    tree = cKDTree(pair['reference_positions_mm'])
    distance, neighbors = tree.query(loc, k=12)
    # Require all neighbors to be local and to originate in the LV wall.
    truth = pair['frame_displacement_mm'][neighbors].mean(axis=-2)
    use = distance[..., -1] <= .55
    available = int(use.sum())
    for displacement in estimates.values():
        use &= np.isfinite(displacement).all(axis=-1)
    errors = {m: np.linalg.norm((d-truth)[use], axis=-1) for m,d in estimates.items()}
    if export is not None:
        np.savez_compressed(export, u=u[idx][use], v=v[idx][use],
                            x=u[0], z=v[:,0], mask=valid,
                            images=np.stack([env(a[k]) for k in a]),
                            errors=np.stack([errors[k] for k in a]))
    return available, errors


@torch.no_grad()
def evaluate(data, out, frames_per_case=2):
    quality = audit_pairs(data, frames_per_case)
    history = json.loads((out/'training.json').read_text(encoding='utf8'))
    datasets, cases = split_data(data)
    if cases != history['cases'] or quality['frames'] != history['frames']:
        raise ValueError('Training and evaluation data differ')
    state = torch.load(out/'best.pt', map_location='cpu', weights_only=True)
    if state['epoch'] != history['best_epoch'] or state['architecture'] != history['architecture']:
        raise ValueError('Checkpoint mismatch')
    model = CardiacCNN(state['architecture'])
    model.load_state_dict(state['state_dict'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.eval().to(device)
    rows, pairs, examples = [], [], []
    previous_case = None
    # Use the same batch shapes as the training-time test pass. Tiny
    # floating-point changes in AMU can otherwise swap nearly tied indices.
    files = datasets['test'].files
    predictions = []
    batch, micro = history['batch_size'], history['microbatch']
    for start in range(0, len(files), batch):
        inputs = torch.stack([datasets['test'][j][0]
                              for j in range(start, min(start+batch, len(files)))])
        for sub in inputs.split(micro):
            predictions.extend(model(sub.to(device)).cpu().numpy())
    for path, cnn in zip(files, predictions):
        case = path.parent.name
        with np.load(path) as f:
            pair = {k: f[k] for k in f.files}
        x, y = pair['x'], pair['y']
        frames = dict(standard=x.mean(0), cnn=cnn, reference=y)
        row = dict(case=case, frame=int(pair['frame']))
        for method in ('standard', 'cnn'):
            a = frames[method]
            row[method+'_mse'] = float(np.mean(np.abs(a-y)**2))
            row[method+'_psnr_db'] = float(peak_signal_noise_ratio(bmode(y), bmode(a), data_range=255))
            row[method+'_ssim'] = float(compare(a, y))
        rows.append(row)
        if previous_case == case:
            export = out/'example_motion.npz' if not pairs else None
            available, errors = movement(last_frames, frames, last_pair, export)
            common = len(errors['cnn'])
            record = dict(case=case, from_frame=row['frame']-1, wall_grid_points=available,
                          common_vectors=common)
            for method, e in errors.items():
                record[method+'_mepe_mm'] = float(e.mean()) if common else None
            pairs.append(record)
        elif len(examples) < 3:
            examples.append(np.stack([bmode(a) for a in frames.values()]))
        previous_case, last_frames, last_pair = case, frames, pair
    save_csv(out/'test_frames.csv', rows)
    if pairs:
        save_csv(out/'test_motion.csv', pairs)
    np.savez(out/'examples.npz', images=np.stack(examples))
    metrics = {}
    for key in list(rows[0])[2:]:
        values = np.array([row[key] for row in rows])
        metrics[key] = dict(mean=float(values.mean()), sd=float(values.std(ddof=1)) if len(values)>1 else None)
    valid = [p for p in pairs if p['common_vectors']]
    for m in ('standard', 'cnn', 'reference'):
        key = m+'_mepe_mm'
        errors = [p[key] for p in valid]
        metrics[key] = dict(mean=float(np.mean(errors)) if errors else None,
                            sd=float(np.std(errors, ddof=1)) if len(errors)>1 else None)
    paired = {key: paired_difference(rows, key) for key in ('mse','psnr_db','ssim')}
    paired['mepe_mm'] = paired_difference(valid,'mepe_mm')
    report = dict(audit=quality, architecture=state['architecture'], best_epoch=state['epoch'],
                  paired_cnn_minus_standard=paired, bootstrap_case_draws=20000, bootstrap_seed=42,
                  test_frames=len(rows), adjacent_pairs=len(pairs), usable_pairs=len(valid),
                  common_vectors=sum(p['common_vectors'] for p in pairs), metrics=metrics,
                  tracking_grid_mm=STEP, max_truth_neighbor_mm=.55, truth_neighbors=12,
                  scope='Polar patch images, independent 60 dB peaks. Mean across valid frame pairs for MEPE.')
    print(json.dumps(report, indent=2, allow_nan=False))
    (out/'evaluation.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--frames-per-case', type=int, default=2)
    evaluate(**vars(parser.parse_args()))
