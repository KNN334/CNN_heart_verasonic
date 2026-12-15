"""Estimate the LV cavity axis in physical space and audit alignment on CAMUS.

Only an explicitly trusted binary LV mask can trigger rotation. Image intensities
are used solely to measure how misleading a whole-image orientation can be.
All transforms are geometrically invertible. Resampling pixels is lossy.
"""
import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from camus_io import load_case

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/lv_axis'
MIN_RATIO = 1.5
MIN_PIXELS = 64


def delta(a, b):
    """Unsigned angular discrepancy for undirected axes, in [0, 90] degrees."""
    return abs((np.asarray(a)-np.asarray(b)+90.) % 180. - 90.)


def _spacing(spacing_xz):
    step = np.asarray(spacing_xz, dtype=float)
    if step.shape != (2,) or not np.all(np.isfinite(step)) or np.any(step <= 0):
        raise ValueError('Expected positive finite lateral and depth spacing in mm')
    return step


def pca(weights, spacing_xz):
    """Angle from +depth towards +lateral in degrees and eigenvalue ratio.

    The nonnegative weights are intensities or a binary cavity mask. Return
    NaN for an unidentifiable axis. Near-circular masks are rejected separately.
    """
    sx, sz = _spacing(spacing_xz)
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 2 or not np.isfinite(w).all() or w.min() < 0:
        raise ValueError('Expected a nonnegative, finite 2D weight map')
    wx, wz = w.sum(axis=0), w.sum(axis=1)
    total = wx.sum()
    if not total:
        return np.nan, np.nan
    x, z = np.arange(len(wx))*sx, np.arange(len(wz))*sz
    x -= np.dot(x, wx)/total
    z -= np.dot(z, wz)/total
    xx = np.dot(x*x, wx)/total
    zz = np.dot(z*z, wz)/total
    xz = np.einsum('ij,i,j->', w, z, x)/total
    lam, vectors = np.linalg.eigh([[xx, xz], [xz, zz]])
    if lam[1] <= 0 or lam[0] <= 1e-12*lam[1]:
        return np.nan, np.nan
    ratio = lam[1]/lam[0]
    if ratio < 1.+1e-12:
        return np.nan, ratio
    angle = np.degrees(np.arctan2(*vectors[:, 1]))
    return (angle+90.) % 180. - 90., ratio


@dataclass(frozen=True)
class AxisTransform:
    """Pixel-center affine from original to aligned (x,z) with unchanged spacing."""
    original_shape: tuple
    aligned_shape: tuple
    spacing_xz: tuple
    matrix: np.ndarray
    angle_deg: float
    status: str

    def apply(self, array, *, labels=False, inverse=False):
        """Map [depth,lateral] or [time,depth,lateral] using one fixed transform.

        Labels use nearest-neighbor interpolation. Intensities and probability
        maps use bilinear interpolation. Apply inverse=True to restore the grid.
        """
        data = np.asarray(array)
        src, dst = self.original_shape, self.aligned_shape
        if inverse:
            src, dst = dst, src
        if data.ndim not in (2, 3) or data.shape[-2:] != src:
            raise ValueError('Input grid does not match the transform')
        if self.status != 'aligned':
            return data.copy()
        if data.ndim == 3:
            return np.stack([self.apply(a, labels=labels, inverse=inverse) for a in data])
        # scipy samples input locations on the output grid, in z,x order.
        a = self.matrix if inverse else np.linalg.inv(self.matrix)
        return ndi.affine_transform(data, a[:2, :2][::-1, ::-1], offset=a[:2, 2][::-1],
                                    output_shape=dst, order=0 if labels else 1,
                                    output=data.dtype if labels else np.float32,
                                    mode='grid-constant', cval=0, prefilter=False)


def fixed_transform(shape_zx, spacing_xz, lv_mask=None, *, trusted=False):
    """Fit one transform per sequence to a trusted cavity mask in a reference frame.

    The quality checks are geometric safeguards, not an anatomical classifier.
    An absent, untrusted, fragmented, truncated or degenerate mask yields an
    identity transform. A field-of-view mask must never be supplied as LV.
    """
    step = _spacing(spacing_xz)
    shape = tuple(int(d) for d in shape_zx)
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError('Expected image height and width')

    def identity(reason):
        return AxisTransform(shape, shape, tuple(step), np.eye(3), 0., reason)

    if lv_mask is None or not trusted:
        return identity('untrusted')
    mask = np.asarray(lv_mask)
    if mask.shape != shape or not np.isin(mask, (0, 1)).all():
        raise ValueError('Expected binary LV mask registered to the image')
    if mask.sum() < MIN_PIXELS:
        return identity('small')
    if mask[[0, -1], :].any() or mask[:, [0, -1]].any():
        return identity('truncated')
    if ndi.label(mask, structure=np.ones((3, 3)))[1] != 1:
        return identity('fragmented')
    angle, ratio = pca(mask, step)
    if not np.isfinite(angle) or ratio < MIN_RATIO:
        return identity('degenerate')
    t = np.radians(angle)
    c, s = np.cos(t), np.sin(t)
    rotation = np.array([[c, -s], [s, c]])
    # Rotate in millimetres. The extra border preserves interpolation support.
    linear = np.diag(1./step) @ rotation @ np.diag(step)
    corners = np.array([[0, 0], [1, 0], [0, 1], [1, 1]]) * (np.array(shape[::-1])-1)
    bounds = corners @ linear.T
    low = np.floor(bounds.min(0))-1
    high = np.ceil(bounds.max(0))+1
    a = np.eye(3)
    a[:2, :2], a[:2, 2] = linear, -low
    dst = tuple((high-low+1).astype(int)[::-1])
    return AxisTransform(shape, dst, tuple(step), a, float(angle), 'aligned')


def audit_case(folder, make_example=False):
    frames, segmentations, sx, sz, info = load_case(folder)
    spacing = (sx, sz)
    ed = int(info['ED'])-1
    es = int(info['ES'])-1
    if ed == es or min(ed, es) < 0 or max(ed, es) >= len(frames):
        raise ValueError('Invalid ED/ES index')
    t = fixed_transform(frames.shape[1:], spacing, segmentations[ed] == 1, trusted=True)
    records = []
    for phase, i in [('ED', ed), ('ES', es)]:
        image, mask = frames[i], segmentations[i] == 1
        angle, ratio = pca(mask, spacing)
        gray, gray_ratio = pca(image, spacing)
        aligned = t.apply(image)
        restored = t.apply(aligned, inverse=True)
        rotated = t.apply(mask, labels=True)
        binary = t.apply(rotated, labels=True, inverse=True)
        changed = np.count_nonzero(binary != mask)
        denom = mask.sum()+binary.sum()
        rot_angle = pca(rotated, spacing)[0]
        roi = segmentations[i] > 0
        records.append(dict(case=folder.name, phase=phase, frame=i+1,
                            mask_deg=angle, mask_ratio=ratio, gray_deg=gray,
                            gray_ratio=gray_ratio, gray_error_deg=delta(angle, gray),
                            original_error_deg=delta(angle, 0.), transform=t.status,
                            fixed_deg=t.angle_deg, aligned_error_deg=delta(rot_angle, 0.),
                            roundtrip_dice=1.-changed/denom if denom else np.nan,
                            changed_pixels=changed,
                            roundtrip_mae_gray=np.mean(abs(restored[roi]-image[roi]))))
    if make_example:
        export_example(frames, segmentations, ed, es, t)
    return records


def export_example(frames, labels, ed, es, t):
    """Local only. Save every frame, the mapping and a preview of one example."""
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import pyplot as plt
    aligned = t.apply(frames)
    masks = t.apply(labels, labels=True)
    restored = t.apply(masks, labels=True, inverse=True)
    np.savez_compressed(OUT/'local_example.npz', aligned=aligned, aligned_labels=masks,
                        restored_labels=restored, forward_xz=t.matrix,
                        inverse_xz=np.linalg.inv(t.matrix), angle_deg=t.angle_deg,
                        spacing_xz_mm=t.spacing_xz, original_shape_zx=t.original_shape,
                        ed_index=ed, es_index=es, status=t.status)
    fig, ax = plt.subplots(2, 3, figsize=(10.8, 6.3), constrained_layout=True)
    for row, (phase, i) in enumerate([('ED', ed), ('ES', es)]):
        for j, (image, mask) in enumerate([(frames[i], labels[i]), (aligned[i], masks[i]),
                                            (frames[i], restored[i])]):
            a = ax[row, j]
            a.imshow(image, cmap='gray', vmin=0, vmax=255)
            a.contour(mask == 1, levels=[.5], colors='#70f0dc', linewidths=1.1)
            a.set(xticks=[], yticks=[])
            if j == 2:
                a.contour(labels[i] == 1, levels=[.5], colors='#ffb342',
                          linestyles='dashed', linewidths=.85)
        ax[row, 0].set_ylabel(phase, fontsize=12)
    for a, label in zip(ax[0], ['Original', f'Fixed ED angle {t.angle_deg:+.1f}°',
                                 'Restored / original (dashes)']):
        a.set_title(label)
    fig.savefig(OUT/'local_example.png', dpi=155)
    plt.close(fig)


def measured():
    """Gray PCA on matched A4C frames. No raw file names or image exports."""
    from PIL import Image
    rows = []
    for j, folder in enumerate(sorted((ROOT/'results/segmentation_inputs').glob('A4C-*')), 1):
        config = json.loads((folder/'grid.json').read_text(encoding='utf8'))
        for method in config['methods']:
            for i in range(1, int(config['frames'])+1):
                with Image.open(folder/method/f'{i:02d}.png') as image:
                    angle, ratio = pca(np.array(image), config['spacing_xz_mm'])
                rows.append(dict(scan=f'A4C-{j:02d}', method=method, frame=i,
                                 gray_deg=angle, gray_ratio=ratio))
    if not rows:
        raise FileNotFoundError('Run cine.py --export-inputs before --measured')
    return rows


def save_csv(path, data):
    with path.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)


def stats(x):
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return dict(n=0)
    return dict(n=len(a), mean=float(a.mean()), median=float(np.median(a)),
                p90=float(np.percentile(a, 90)), max=float(a.max()))


def summarize(rows, scans):
    two = [rows[i:i+2] for i in range(0, len(rows), 2)]
    aligned = [r for r in rows if r['transform'] == 'aligned']
    summary = dict(cases=len(two), applied_cases=len(aligned)//2,
                   min_ratio=MIN_RATIO, min_pixels=MIN_PIXELS)
    for name in ('gray_error_deg', 'original_error_deg', 'aligned_error_deg',
                 'roundtrip_dice', 'roundtrip_mae_gray', 'changed_pixels', 'mask_ratio'):
        sample = rows if name in ('gray_error_deg', 'original_error_deg', 'mask_ratio') else aligned
        summary[name] = stats([r[name] for r in sample])
    for phase in ('ED', 'ES'):
        sample = [r for r in rows if r['phase'] == phase]
        summary[phase] = {k: stats([r[k] for r in sample])
                          for k in ('gray_error_deg', 'original_error_deg', 'aligned_error_deg')}
    for k in ('mask_deg', 'gray_deg'):
        summary['phase_change_'+k] = stats([delta(ed[k], es[k]) for ed, es in two])
    for name in sorted({r['scan'] for r in scans}):
        subset = [r for r in scans if r['scan'] == name]
        def spread(key, group):
            v = np.array([r['gray_deg'] for r in subset if r[key] == group])
            return np.nanmax(delta(v[:, None], v))
        summary[name] = dict(
            gray_ratio=stats([r['gray_ratio'] for r in subset]),
            over_time_deg={m: float(spread('method', m)) for m in sorted({r['method'] for r in subset})},
            between_methods_deg=stats([spread('frame', f) for f in sorted({r['frame'] for r in subset})]))
    return summary


def figure(rows, scans):
    """Plot aggregate statistics only. All axis angles are modulo 180 degrees."""
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import pyplot as plt
    mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.titlesize': 10, 'axes.titleweight': 'bold',
                         'axes.titlepad': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.edgecolor': '#8b99a4',
                         'axes.titlecolor': '#162f49', 'legend.frameon': False,
                         'axes.linewidth': .7})
    fig, axes = plt.subplots(2, 2, figsize=(9.35, 6.3))
    fig.subplots_adjust(left=.092, right=.98, top=.92, bottom=.098, wspace=.32, hspace=.57)
    blue, orange, green = '#284e80', '#b35224', '#007f72'
    for a in axes.flat:
        a.set_axisbelow(True)
        a.grid(axis='y', color='#dfe6ed', lw=.6)
    a, b, c, d = axes.flat
    pairs = [rows[i:i+2] for i in range(0, len(rows), 2)]

    def cumulative(panel, data, title, col):
        v = np.sort(np.asarray(data, dtype=float))
        v = v[np.isfinite(v)]
        if len(v):
            panel.step(np.r_[0., v, 90.], np.r_[0., np.arange(1, len(v)+1)/len(v), 1.]*100,
                       where='post', lw=1.9, color=col, label=title)

    for panel in (a, b):
        panel.set(xlim=(0, 90), ylim=(0, 103), xticks=np.arange(0,91,15),
                  yticks=np.arange(0,101,25))
    cumulative(a, [r['gray_error_deg'] for r in rows], 'Intensity PCA', orange)
    cumulative(a, [r['original_error_deg'] for r in rows], 'Vertical axis', blue)
    a.set(title='a   CAMUS · angle to LV mask axis', xlabel='Axis discrepancy (°)',
          ylabel='Cumulative frames (%)')
    a.legend(loc='lower right', fontsize=8)
    for key, label, color in [('gray_deg', 'Intensity PCA', orange), ('mask_deg', 'LV mask PCA', green)]:
        cumulative(b, [delta(ed[key], es[key]) for ed, es in pairs], label, color)
    b.set(title='b   CAMUS · phase stability', xlabel='ED to ES axis change (°)',
          ylabel='Cumulative cases (%)')
    b.legend(loc='lower right', fontsize=8)
    for _, es in pairs:
        c.plot([0, 1], [es['original_error_deg'], es['aligned_error_deg']],
               color='#b8c6d7', alpha=.7, lw=.85)
    medians = [np.median([es[k] for _, es in pairs]) for k in ('original_error_deg', 'aligned_error_deg')]
    c.plot([0, 1], medians, 'o-', color=blue, lw=2, ms=5, label='Median')
    c.set(xticks=[0, 1], xticklabels=['Original', 'Fixed ED angle'], xlim=(-.18, 1.18),
          title='c   CAMUS · end-systolic residual', ylabel='LV mask tilt from vertical (°)')
    c.legend(loc='upper right', fontsize=8)
    if scans:
        for name, color in zip(sorted({r['scan'] for r in scans}), (blue, orange, green)):
            subset = [r for r in scans if r['scan'] == name]
            frames = sorted({r['frame'] for r in subset})
            spread = []
            for f in frames:
                v = np.array([r['gray_deg'] for r in subset if r['frame'] == f])
                spread.append(np.nanmax(delta(v[:, None], v)))
            d.plot(frames, spread, color=color, marker='o', ms=3, label=name)
        d.set(title='d   Measured · intensity PCA across methods',
              xlabel='Inferred frame', ylabel='Largest axis discrepancy (°)',
              xticks=[1, 5, 10, 15, 20], ylim=(0, max(17, d.get_ylim()[1]*1.22)))
        d.legend(loc='upper center', fontsize=8, ncol=3, handlelength=1.1, columnspacing=1.)
    else:
        d.scatter([r['roundtrip_mae_gray'] for r in rows],
                  [r['roundtrip_dice'] for r in rows], s=11, alpha=.7, color=green)
        d.set(title='d   CAMUS · round-trip interpolation',
              xlabel='Grayscale MAE', ylabel='Round-trip mask Dice')
    fig.savefig(OUT/'lv_axis.png', dpi=300)
    plt.close(fig)


def run(count, with_measured, example):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for j in range(1, count+1):
        folder = ROOT/'datasets/camus'/f'patient{j:04d}'
        rows.extend(audit_case(folder, make_example=(example and j == 1)))
        if j % 10 == 0 or j == count:
            print('CAMUS', j, flush=True)
    save_csv(OUT/'lv_axis_camus.csv', rows)
    scans = measured() if with_measured else []
    if scans:
        save_csv(OUT/'lv_axis_measured.csv', scans)
    summary = summarize(rows, scans)
    figure(rows, scans)
    (OUT/'lv_axis_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n',
                                            encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=94)
    parser.add_argument('--measured', action='store_true', help='Also audit A4C intensity axes')
    parser.add_argument('--example', action='store_true', help='Write the first CAMUS sequence locally')
    args = parser.parse_args()
    if args.count < 1:
        parser.error('Expected at least one CAMUS case')
    run(args.count, args.measured, args.example)
