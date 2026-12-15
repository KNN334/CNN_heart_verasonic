"""Whole-image directional sharpness and descriptive frame variation.

No contrast metrics are computed. Values are proxies, not measured PSF widths.
"""

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter


def sharpness(image, x_mm, z_mm, valid, sigma_mm=.5):
    """Mean absolute Gaussian derivative on the common valid scan support.

    sigma_mm is an explicit analysis setting, fixed across methods. The
    support mask describes acquisition/interpolation validity only.
    """
    image = np.asarray(image, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    dx, dz = float(np.diff(x_mm).mean()), float(np.diff(z_mm).mean())
    if min(dx, dz, sigma_mm) <= 0 or image.shape != (len(z_mm), len(x_mm)) or valid.shape != image.shape:
        raise ValueError("Image coordinates/validity do not match")
    if not (np.allclose(np.diff(x_mm), dx) and np.allclose(np.diff(z_mm), dz)):
        raise ValueError("Uniform physical grid required")
    margin = int(np.ceil(4 * max(sigma_mm / dz, sigma_mm / dx)))
    support = binary_erosion(valid, iterations=margin, border_value=0)
    if not support.any():
        raise ValueError("Insufficient valid support for Gaussian derivatives")
    gx = gaussian_filter(image, (sigma_mm / dz, sigma_mm / dx), order=(0, 1)) / dx
    gz = gaussian_filter(image, (sigma_mm / dz, sigma_mm / dx), order=(1, 0)) / dz
    return dict(lateral_sharpness_per_mm=float(np.abs(gx[support]).mean()),
                axial_sharpness_per_mm=float(np.abs(gz[support]).mean()),
                derivative_sigma_mm=sigma_mm, valid_samples=int(support.sum()),
                CNR=None, gCNR=None)


def stability(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Need at least two finite frame measurements")
    mean = float(values.mean())
    return dict(mean=mean, std_population=float(values.std()),
                coefficient_of_variation=float(values.std() / abs(mean)) if mean else None,
                adjacent_absolute_change=float(np.abs(np.diff(values)).mean()),
                frames=len(values), interpretation="descriptive_motion_and_noise_not_separated")
