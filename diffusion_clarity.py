"""Paired display measurements for the three local A4C B-mode sequences.

Reuses the preselected strips in a4c_roi.json. Distances are along the strip
normal, positive toward greater depth. Display values use the same 60 dB scale
as cine.export_inputs. Neither the strips nor comp31 are anatomical labels.
"""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from clarity import local_quality, roi_grid

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / 'results' / 'segmentation_inputs'
OUT = ROOT / 'results' / 'diffusion'
METHODS = ('comp31', 'cnn', 'unsharp', 'diffusion')
SCANS = ('A4C-01', 'A4C-02', 'A4C-03')
COUNTS = ('frames', 'valid_transitions', 'shared_transitions', 'adjacent_pairs',
          'shared_adjacent_pairs')


def load_gray(path, shape):
    with Image.open(path) as image:
        if image.mode != 'L' or image.size[::-1] != tuple(shape):
            raise ValueError(f'Expected 8-bit grayscale {shape} at {path}')
        return np.asarray(image)


def strip_indices(grid, config, sector):
    if (grid['axis_order'] != ['depth_z', 'lateral_x'] or
            grid['dynamic_range_db'] != 60 or grid['frames'] != 20 or
            grid['origin_xz_mm'] != [-80., 0.] or grid['spacing_xz_mm'] != [.25, .25] or
            grid['shape_zx'] != [529, 641]):
        raise ValueError('Expected the original Cartesian grid from cine.export_inputs')
    x, z = roi_grid(config)
    x0, z0 = grid['origin_xz_mm']
    dx, dz = grid['spacing_xz_mm']
    rc = np.stack([(z-z0)/dz, (x-x0)/dx])
    if np.any(map_coordinates(sector.astype(float), rc, order=1) < 1 - 1e-8):
        raise ValueError('The selected strip extends outside the common sector')
    return rc


def measure(image, rc):
    # Interpolate displayed gray levels, preserving quantization and clipping.
    gray = map_coordinates(image, rc, order=1, output=np.float64)
    return local_quality(10.**((gray/255. - 1.) * 3.), 1.)


def sequence_frames(scan, folder, shape):
    for frame in range(1, 21):
        yield {m: load_gray((folder if m in ('comp31', 'cnn') else OUT/scan)
                            /m/f'{frame:02d}.png', shape) for m in METHODS}


def paired(scan, frames, rc, sector):
    """Assess the fixed strip and full-sector pixel changes, one scan at a time.

    Temporal gray changes use the same pixels across adjacent frames without
    motion correction. Temporal midpoint changes require consecutive shared fits.
    """
    rows = []
    last_pixels = last_midpoints = None
    for frame, images in enumerate(frames, 1):
        ref = 'comp31'
        q = {m: measure(images[m], rc) for m in METHODS}
        pixels = {m: images[m][sector].astype(np.int16) for m in METHODS}
        valid = all(r['transition_mm'] is not None for r in q.values())
        mid = {m: q[m]['midpoint_mm'] for m in METHODS} if valid else None
        for m in METHODS:
            shift = step = step_diff = width_diff = None
            if valid:
                width_diff = q[m]['transition_mm'] - q[ref]['transition_mm']
                shift = mid[m] - mid[ref]
                if last_midpoints is not None:
                    step = mid[m] - last_midpoints[m]
                    step_diff = step - (mid[ref] - last_midpoints[ref])
            dt = residual_dt = None
            if last_pixels is not None:
                change = pixels[m] - last_pixels[m]
                dt = np.abs(change).mean()
                residual_dt = np.abs(change - (pixels[ref] - last_pixels[ref])).mean()
            rows.append(dict(
                scan=scan, frame=frame, method=m, shared=int(valid), **q[m],
                contrast_change_db=q[m]['contrast_db'] - q[ref]['contrast_db'],
                gcnr_change=q[m]['gcnr'] - q[ref]['gcnr'],
                transition_change_mm=width_diff, midpoint_shift_mm=shift,
                abs_midpoint_shift_mm=abs(shift) if valid else None,
                abs_midpoint_step_mm=abs(step) if step is not None else None,
                abs_step_difference_mm=abs(step_diff) if step_diff is not None else None,
                gray_mae=np.abs(pixels[m]-pixels[ref]).mean(),
                gray_step_mae=dt, residual_step_mae=residual_dt))
        last_pixels, last_midpoints = pixels, mid
    return rows


def summarize(rows):
    """Mean across frames, then equal weights across recordings.

    Exclude invalid fits jointly. Leave the overall mean blank if any scan
    lacks observations of that metric, while retaining all individual counts.
    """
    scans = sorted({r['scan'] for r in rows})
    metrics = [key for key in rows[0] if key not in ('scan', 'method', 'frame', 'shared')]
    stats = []
    for scan in scans:
        for m in METHODS:
            data = [r for r in rows if r['scan'] == scan and r['method'] == m]
            entry = dict(scan=scan, method=m, frames=len(data),
                         valid_transitions=sum(r['transition_mm'] is not None for r in data),
                         shared_transitions=sum(r['shared'] for r in data),
                         adjacent_pairs=sum(r['gray_step_mae'] is not None for r in data),
                         shared_adjacent_pairs=sum(r['abs_midpoint_step_mm'] is not None for r in data))
            for key in metrics:
                vals = [r[key] for r in data if r[key] is not None and
                        (key not in ('transition_mm', 'midpoint_mm') or r['shared'])]
                entry[key] = float(np.mean(vals)) if vals else None
            stats.append(entry)
    for m in METHODS:
        data = [r for r in stats if r['method'] == m and r['scan'] in scans]
        entry = dict(scan='A4C', method=m)
        entry.update({k: sum(r[k] for r in data) for k in COUNTS})
        for key in metrics:
            vals = [r[key] for r in data]
            entry[key] = None if None in vals else float(np.mean(vals))
        stats.append(entry)
    return stats


def plot(stats, path):
    """Only paired measurements of the two methods applied to the 31-DW input."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    cases = {(r['scan'], r['method']): r for r in stats}
    n = cases['A4C', 'comp31']
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
    fig.subplots_adjust(top=.765, bottom=.17, left=.11, right=.969, hspace=.79, wspace=.54)
    navy, light = '#163249', '#53677a'
    fig.text(.03, .931, 'A4C   /   Changes from the 31-angle input', weight='bold',
             fontsize=17, color=navy)
    fig.text(.03, .878, f"Three recordings   ·   {n['frames']} frames   ·   "
             f"{n['shared_transitions']} shared transitions   ·   "
             f"{n['adjacent_pairs']} adjacent pairs", color=light, fontsize=10)
    panels = [
        ('transition_change_mm', '20–80% width change (mm)'),
        ('contrast_change_db', 'Contrast change (dB)'),
        ('gcnr_change', 'gCNR change'),
        ('abs_midpoint_shift_mm', 'Mean absolute shift (mm)'),
        ('gray_mae', 'Mean absolute residual (gray)'),
        ('residual_step_mae', 'Residual change (gray)'),
    ]
    for i, (ax, (key, title)) in enumerate(zip(axes.flat, panels)):
        ax.set_title(title, loc='left', fontsize=10.6, weight='bold', color=navy, pad=9)
        ax.set_axisbelow(True)
        ax.axvline(0, lw=1.15, color='#8393a5')
        ax.grid(axis='x', color='#e1e7ec', lw=.7)
        for j, (m, color) in enumerate((('diffusion', '#007f73'), ('unsharp', '#ac562c'))):
            for k, scan in enumerate(SCANS):
                value = cases[scan, m][key]
                if value is not None:
                    ax.scatter(value, j-.27+.17*k, s=27, facecolor='white',
                               edgecolor=color, linewidth=1.15)
            mean = cases['A4C', m][key]
            if mean is not None:
                ax.scatter(mean, j+.3, s=49, c=color, marker='D', zorder=4)
        ax.set_yticks([0, 1], ['Diffusion', 'Unsharp'])
        ax.set_ylim(1.5, -.5)
        ax.tick_params(labelsize=9, length=0, pad=5, colors=light)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.margins(x=.13)
        ax.spines[:].set_visible(False)
    fig.text(.03, .072, 'Open circles show recording means. Diamonds give each recording equal weight. '
             'Positive width changes indicate a broader transition.', fontsize=9, color=navy)
    fig.text(.03, .032, 'Shift refers to the 50% crossing. Residuals use 8-bit gray levels over the common sector. '
             'Motion contributes to changes between frames.', fontsize=9, color=light)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    config = json.loads((ROOT/'a4c_roi.json').read_text('utf-8-sig'))
    rows = []
    for scan in SCANS:
        folder = INPUTS/scan
        grid = json.loads((folder/'grid.json').read_text('utf8'))
        sector = load_gray(folder/'sector.png', grid['shape_zx']) > 0
        rc = strip_indices(grid, config[scan], sector)
        rows.extend(paired(scan, sequence_frames(scan, folder, sector.shape), rc, sector))
    stats = summarize(rows)
    for name, table in [('clarity_frames', rows), ('clarity_summary', stats)]:
        with (OUT/f'{name}.csv').open('w', newline='', encoding='utf8') as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(table)
    plot(stats, OUT/'clarity.png')


if __name__ == '__main__':
    main()
