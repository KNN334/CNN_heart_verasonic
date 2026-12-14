"""Digital rotating-disk benchmark for the envelope tracker in tracking.py.

This supplementary simulation uses ideal rigidly rotating speckle and
independent measurement noise. It has no RF acquisition, beamforming, CNN,
or motion compensation. It cannot reproduce the experimental comparisons
of Lu et al., IEEE TUFFC 2023, Figs. 5-7 (doi:10.1109/TUFFC.2023.3326377).

Run python -B phantom.py to regenerate the CSV, NPZ and metadata files.
"""

import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from tracking import track


OUT = Path(__file__).resolve().parent / "results" / "phantom"
RADIUS_MM = 50.0
STEP_MM = 0.25
DT_S = 1.0 / 1500.0
START_S = 90 * DT_S
SPEEDS = np.arange(13)
SEEDS = (101, 102, 103, 104, 105)
AXIS_MM = np.arange(-224, 225) * STEP_MM
X, Z = np.meshgrid(AXIS_MM, AXIS_MM)  # right, down, origin at disk center
DISK = np.hypot(X, Z) <= RADIUS_MM
CYSTS_MM = np.array([[0., -24.], [24., 0.], [0., 24.], [-24., 0.]])
CYST_RADIUS_MM = 4.0
CORE_MM = 3.0
ANNULUS_MM = (6.0, 9.0)
SIGMA_MM = 0.35
NOISE_SD = 0.05
DR_DB = 60.0
OVERSAMPLE = 2


def rotate(x, z, angle):
    """Positive angle rotates clockwise on a depth-down display."""
    c, s = np.cos(angle), np.sin(angle)
    return c*x - s*z, s*x + c*z


def cyst_distance(x, z, angle):
    """Distance in mm to the nearest rotating cyst center."""
    cx, cz = rotate(*CYSTS_MM.T, angle)
    return np.minimum.reduce([np.hypot(x-i, z-j) for i, j in zip(cx, cz)])


def make_disk(seed):
    """Build oversampled, isotropically blurred complex Gaussian speckle.

    Zero the tissue inside the cysts before blurring. The circular PSF
    commutes with rotation. Both frames sample this same continuous spline
    field independently, without rotating one measured image into the next.
    """
    rng = np.random.default_rng(seed)
    spacing = STEP_MM / OVERSAMPLE
    axis = np.arange(-(AXIS_MM.size//2)*OVERSAMPLE,
                     (AXIS_MM.size//2)*OVERSAMPLE + 1) * spacing
    x, z = np.meshgrid(axis, axis)
    distance = cyst_distance(x, z, 0)
    r = np.hypot(x, z)
    tissue = (r <= RADIUS_MM) & (distance > CYST_RADIUS_MM)
    interior = (r < RADIUS_MM-2) & (distance > CYST_RADIUS_MM+2)
    splines = []
    for _ in range(2):
        white = rng.standard_normal(x.shape) * tissue
        field = ndimage.gaussian_filter(white, SIGMA_MM / spacing)
        field /= field[interior].std()
        splines.append(ndimage.spline_filter(field, order=3))
    # Use paired noise realizations across speeds. Noise is independent
    # between the two frames, and every seed has its own tissue and noise.
    noise = rng.normal(0., NOISE_SD, (2, 2, *X.shape))
    return splines, noise


def envelope(splines, noise, angle):
    """Inverse-map the physical grid to the object at its initial phase."""
    x0, z0 = rotate(X, Z, -angle)
    coords = (np.stack([z0, x0]) - AXIS_MM[0]) * (OVERSAMPLE / STEP_MM)
    channels = [ndimage.map_coordinates(s, coords, order=3, prefilter=False) + n
                for s, n in zip(splines, noise)]
    return np.hypot(*channels).astype(np.float32)


def bmode(env):
    """Peak-normalized 60 dB, 8-bit display. Tracking uses the linear data."""
    db = 20 * np.log10(np.maximum(env / env.max(), 10**(-DR_DB/20)))
    return np.clip(255 * (db + DR_DB) / DR_DB, 0, 255).astype(np.uint8)


def contrast(core, background):
    """CNR and generalized CNR on uint8 intensities, paper Eqs. (5)-(6)."""
    scale = np.sqrt(core.var() + background.var())
    cnr = 20 * np.log10(abs(core.mean() - background.mean()) / scale)
    p = np.bincount(core, minlength=256) / core.size
    q = np.bincount(background, minlength=256) / background.size
    return cnr, 1.0 - np.minimum(p, q).sum()


def cyst_metrics(image, angle):
    """Use a core and separated local background annulus for each cyst."""
    values = []
    for cx, cz in zip(*rotate(*CYSTS_MM.T, angle)):
        d = np.hypot(X-cx, Z-cz)
        core = image[d <= CORE_MM]
        background = image[(d >= ANNULUS_MM[0]) & (d <= ANNULUS_MM[1])]
        values.append(contrast(core, background))
    return np.asarray(values)


def angular_velocity(x, z, dx, dz):
    """Signed angle of the displacement chord divided by the time step."""
    cross = x*dz - z*dx
    dot = x*(x + dx) + z*(z + dz)
    return np.arctan2(cross, dot) / DT_S


def evaluate_pair(a, b, omega):
    """Measure motion on accepted in-tissue estimates, with fixed ROI rules."""
    v = track(a, b, DISK, STEP_MM)
    x, z = AXIS_MM[v['x_px']], AXIS_MM[v['z_px']]
    r = np.hypot(x, z)
    # Angular speed is ill-conditioned close to the rotation center.
    # Retain the rim in the denominator to expose window-related exclusions.
    roi = ((r >= 5) & (r <= RADIUS_MM)
           & (cyst_distance(x, z, omega*START_S) > CYST_RADIUS_MM))
    valid = roi & np.isfinite(v['ncc'])
    if not valid.any():
        raise RuntimeError(f'No accepted vectors at {omega} rad/s')
    tx, tz = rotate(x, z, omega*DT_S)
    ux, uz = tx - x, tz - z
    dx, dz = (np.where(valid, v[k], np.nan) for k in ('dx_mm', 'dz_mm'))
    epe = np.hypot(dx-ux, dz-uz)
    w_hat = angular_velocity(x[valid], z[valid], dx[valid], dz[valid]).mean()
    measures = dict(mepe_mm=epe[valid].mean(), omega_hat_rad_s=w_hat,
                    rave_pct=100*abs(w_hat - omega)/omega if omega else None,
                    n_roi=int(roi.sum()), n_valid=int(valid.sum()),
                    coverage=valid.sum()/roi.sum())
    maps = dict(dx_mm=dx, dz_mm=dz, dx_true_mm=ux, dz_true_mm=uz,
                ncc=np.where(valid, v['ncc'], np.nan), epe_mm=epe,
                roi=roi, valid=valid)
    return measures, maps, x, z


def summarize(rows):
    """Equal weight per independent speckle replicate, SD across replicates."""
    for omega in SPEEDS:
        group = [row for row in rows if row['omega_rad_s'] == omega]
        result = dict(omega_rad_s=omega, rim_cm_s=omega*RADIUS_MM/10, n_seeds=len(group))
        for key in ('cnr_db', 'gcnr', 'mepe_mm', 'rave_pct', 'omega_hat_rad_s', 'coverage'):
            vals = [row[key] for row in group if row[key] is not None]
            result[key] = np.mean(vals) if vals else None
            result[key + '_sd'] = np.std(vals, ddof=1) if len(vals) > 1 else None
        yield result


def save_csv(name, rows):
    with (OUT/name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    rows, examples = [], []
    for seed in SEEDS:
        splines, noise = make_disk(seed)
        for omega in SPEEDS:
            angle = omega*START_S
            a = envelope(splines, noise[0], angle)
            b = envelope(splines, noise[1], angle + omega*DT_S)
            measures, maps, x, z = evaluate_pair(a, b, omega)
            image = bmode(a)
            cnr, gcnr = cyst_metrics(image, angle).mean(axis=0)
            rows.append(dict(seed=seed, omega_rad_s=omega, rim_cm_s=omega*RADIUS_MM/10,
                             cnr_db=cnr, gcnr=gcnr, **measures))
            if seed == SEEDS[0]:
                examples.append(dict(bmode0=image, bmode1=bmode(b), **maps))
        print(f'Synthetic disk {seed} completed', flush=True)
    save_csv('replicates.csv', rows)
    save_csv('curves.csv', list(summarize(rows)))
    fields = {key: np.stack([e[key] for e in examples]) for key in examples[0]}
    np.savez_compressed(OUT/'examples.npz', seed=SEEDS[0], omega_rad_s=SPEEDS,
                        x_axis_mm=AXIS_MM, z_axis_mm=AXIS_MM, x_mm=x, z_mm=z,
                        dt_s=DT_S, start_s=START_S, **fields)
    settings = dict(
        experiment='Synthetic disk, envelope tracking only. No experimental RF or imaging comparison.',
        coordinates='mm relative to disk center, x right, z down, clockwise positive',
        radius_mm=RADIUS_MM, step_mm=STEP_MM, start_s=START_S, dt_s=DT_S,
        seeds=SEEDS, example_seed=SEEDS[0], initial_cyst_centers_mm=CYSTS_MM.tolist(),
        cyst_radius_mm=CYST_RADIUS_MM, core_radius_mm=CORE_MM, background_annulus_mm=ANNULUS_MM,
        psf_gaussian_sigma_mm=SIGMA_MM, field_oversampling=OVERSAMPLE,
        independent_noise_sd_per_quadrature=NOISE_SD, dynamic_range_db=DR_DB,
        contrast='Frame 0, 8-bit B-mode, 256 histogram bins. Equal weight for four cysts.',
        tracking='Linear envelope. Full disk window support, centers in tissue at radius >=5 mm.',
        coverage='Valid vectors / eligible tissue centers including the rim.',
        aggregation='Mean and sample SD across seeds. RAVE undefined for zero speed.')
    (OUT/'settings.json').write_text(json.dumps(settings, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
