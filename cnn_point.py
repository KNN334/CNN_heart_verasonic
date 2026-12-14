"""Static targets on the polar sampling grid used by the released CNN.

Run fetch_assets.py --only author first. No patient data are needed.
Synthetic targets are aligned with polar samples and measured along an arc
at fixed radius. These responses depend on the nonlinear model, input scale
and sampling. They do not establish physical resolution in tissue.
"""
import argparse
import csv

import numpy as np
import torch

from beamform import DAS, DEVICE, ROOT, grid
from inference import Reconstructor
from psf_benchmark import DEPTHS, LEVEL, geometry, main_width, point_rf

OUT = ROOT / 'results' / 'cnn_point'
GAINS = (100, 1000, 4000)
PAIR_GAIN = 1000


def pair_dip(profile, center, half_gap):
    """Peak windows: +/- one quarter of the arc separation around each target."""
    half_window = half_gap // 2
    if half_gap < 1 or min(center, len(profile)-1-center) < half_gap+half_window:
        raise ValueError('Pair outside profile')
    peaks = [profile[j-half_window:j+half_window+1].max()
             for j in (center-half_gap, center+half_gap)]
    if min(peaks) <= 0:
        raise ValueError('Invalid target peak')
    return 20*np.log10(max(float(profile[center]), 1e-12)/min(peaks))


def synthesize(m, das, r, angles):
    """Sum independent point echoes in RF before beamforming or inference."""
    rf = sum(point_rf(m, r*np.cos(a), r*np.sin(a)) for a in angles)
    return das(rf)


def cuts(model, iq, select, row, gain):
    """Scale the linear channel responses before applying the nonlinear model."""
    x = iq[select] * np.float32(gain)
    profiles = dict(standard=abs(x[:, row].mean(0)),
                    cnn=abs(model.predict(x)[row]),
                    comp31=abs(iq[:, row].mean(0))*gain)
    for name, values in profiles.items():
        if not np.isfinite(values).all() or values.max() <= 0:
            raise ValueError('Invalid profile: '+name)
    return profiles


def write_csv(name, rows):
    with (OUT/name).open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(device=DEVICE):
    m, model = geometry(), Reconstructor()
    radius, theta = grid(132.)
    if (len(radius), len(theta)) != (308, 160):
        raise ValueError('Expected the measured 308 x 160 polar grid')
    center = len(theta)//2
    das = DAS(m, radius[:, None]*np.sin(theta), radius[:, None]*np.cos(theta),
              device=device)
    OUT.mkdir(exist_ok=True, parents=True)
    single, pairs, profiles = [], [], []
    for depth in DEPTHS:
        i = int(np.argmin(abs(radius-depth)))
        r = radius[i]
        offsets = r * (theta-theta[center])
        params = dict(radius_mm=r, center_deg=np.degrees(theta[center]),
                      pitch_mm=offsets[center+1])
        one = synthesize(m, das, r, [theta[center]])
        for gain in GAINS:
            for name, env in cuts(model, one, m['select'], i, gain).items():
                width = main_width(offsets, env)
                single.append(dict(**params, gain=gain, method=name,
                                   lateral_width_mm=width,
                                   peak_offset_mm=offsets[env.argmax()],
                                   peak_amplitude=env.max()))
                if gain == PAIR_GAIN:
                    profiles.extend(dict(radius_mm=r, gain=gain, method=name,
                                         offset_mm=u, normalized_amplitude=v)
                                    for u, v in zip(offsets, env/env.max()))
                print(f'{r:.3f} mm | {gain} | {name} | width {width:.4f}', flush=True)
    write_csv('cnn_point.csv', single)
    write_csv('cnn_profiles.csv', profiles)
    for depth in DEPTHS:
        i = int(np.argmin(abs(radius-depth)))
        r = radius[i]
        for gap in range(1, 7):
            angles = theta[[center-gap, center+gap]]
            two = synthesize(m, das, r, angles)
            for name, env in cuts(model, two, m['select'], i, PAIR_GAIN).items():
                dip = pair_dip(env, center, gap)
                pairs.append(dict(radius_mm=r, gain=PAIR_GAIN, method=name,
                                  gap_samples=2*gap, arc_mm=r*(angles[1]-angles[0]),
                                  center_db=dip, resolved=int(dip <= 20*np.log10(LEVEL))))
        print(f'Finished pairs at {r:.3f} mm', flush=True)
    write_csv('cnn_pairs.csv', pairs)


def plot():
    """Read the saved tables so all plotted values are independently accessible."""
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import pyplot as plt

    def read(name):
        with (OUT/name).open(encoding='utf8') as stream:
            return list(csv.DictReader(stream))

    def values(rows, column):
        return np.array([float(p[column]) for p in rows])

    single, pairs, profiles = [read(n) for n in ('cnn_point.csv', 'cnn_pairs.csv',
                                                 'cnn_profiles.csv')]
    radius = np.unique(values(single, 'radius_mm'))[2]
    selected = [p for p in single if float(p['radius_mm']) == radius]
    pitch = float(selected[0]['pitch_mm'])
    mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.titlesize': 10, 'axes.titleweight': 'bold',
                         'axes.titlepad': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.edgecolor': '#8b99a4',
                         'axes.titlecolor': '#162f49', 'legend.frameon': False,
                         'axes.linewidth': .7})
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.6))
    fig.subplots_adjust(left=.067, right=.985, bottom=.18, top=.76, wspace=.37)
    for name, label, colour, style, marker in [
            ('standard', 'Standard 3 DW', '#284e80', '-', 'o'),
            ('cnn', 'Released CNN', '#b35224', '--', 's'),
            ('comp31', 'Uniform 31 DW', '#007f72', ':', '^')]:
        near = [p for p in profiles if p['method'] == name and float(p['radius_mm']) == radius
                and abs(float(p['offset_mm'])) < 4.5]
        ax[0].plot(values(near, 'offset_mm'), 20*np.log10(values(near, 'normalized_amplitude')),
                   color=colour, ls=style, label=label, marker=marker, ms=3)
        at_gain = [p for p in single if p['method'] == name and int(p['gain']) == PAIR_GAIN]
        ax[1].plot(values(at_gain, 'radius_mm'), values(at_gain, 'lateral_width_mm'),
                   color=colour, ls=style, marker=marker, ms=4)
        two = [p for p in pairs if p['method'] == name and float(p['radius_mm']) == radius
               and int(p['gap_samples']) <= 8]
        ax[2].plot(values(two, 'arc_mm'), values(two, 'center_db'),
                   color=colour, marker=marker, ls='none', ms=5, mfc='none')
    for a in ax:
        a.set_axisbelow(True)
        a.grid(axis='y', color='#dfe6ed', lw=.6)
    for a in (ax[0], ax[2]):
        a.axhline(-6, color='#6c7885', lw=.9, ls='--')
    ax[0].set(title=f'a   Single point at {radius:.3f} mm', xlabel='Arc offset (mm)',
              ylabel='Amplitude (dB)', ylim=(-45, 1))
    ax[1].set(title='b   Width across depths', xlabel='Radius (mm)',
              ylabel='Width at −6 dB (mm)', xticks=DEPTHS, ylim=(1, 5))
    ax[2].set(title=f'c   Two points at {radius:.3f} mm', xlabel='Arc separation (mm)',
              ylabel='Center / weaker peak (dB)', ylim=(-16, 2),
              xticks=2*pitch*np.arange(1, 5))
    fig.legend(*ax[0].get_legend_handles_labels(), loc='upper center', ncol=3)
    fig.savefig(OUT/'cnn_point.png', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default=DEVICE,
                        help='Device for DAS. Inference uses the ONNX runtime provider.')
    parser.add_argument('--plot-only', action='store_true', help='Read cached CSV results')
    args = parser.parse_args()
    if not args.plot_only:
        torch.set_num_threads(min(4, torch.get_num_threads()))
        run(args.device)
    plot()
