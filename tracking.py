"""Envelope speckle tracking for the Cartesian reconstruction, Lu et al. §II-C.

The paper specifies overlapping windows, FFT-based normalized correlation,
parabolic peak fitting and coarse-to-fine refinement. Window dimensions,
search radii, strides and quality threshold below are local choices in pixels.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import fft, ndimage


# (template side, stride, residual search radius) in Cartesian pixels.
COARSE = (33, 16, 8)
FINE = (17, 8, 3)
MIN_NCC = 0.5


def _box_sums(patches, side):
    """Sum each fully contained square window via an integral image."""
    integral = np.pad(patches, ((0, 0), (1, 0), (1, 0)))
    integral = integral.cumsum(axis=1, dtype=np.float64).cumsum(axis=2)
    return (integral[:, side:, side:] - integral[:, side:, :-side]
            - integral[:, :-side, side:] + integral[:, :-side, :-side])


def _ncc(templates, searches):
    """Batched zero-mean normalized cross-correlation at all valid lags."""
    side = templates.shape[-1]
    width = searches.shape[-1] - side + 1
    templates = templates - templates.mean(
        axis=(1, 2), keepdims=True, dtype=np.float64).astype(np.float32)
    searches = searches - searches.mean(
        axis=(1, 2), keepdims=True, dtype=np.float64).astype(np.float32)
    # Lags 0 .. width-1 are valid linear correlations even though the FFT
    # itself is cyclic. No template sample wraps around at these offsets.
    size = fft.next_fast_len(searches.shape[-1], real=True)
    shape = (size, size)
    cross = fft.rfft2(searches, s=shape) * fft.rfft2(templates, s=shape).conj()
    numerator = fft.irfft2(cross, s=shape)[:, :width, :width]
    energy = (templates ** 2).sum(axis=(1, 2), keepdims=True)
    local = (_box_sums(np.square(searches, dtype=np.float64), side)
             - _box_sums(searches, side) ** 2 / side**2)
    denom = np.sqrt(np.maximum(local, 0) * energy)
    scores = np.full_like(numerator, -np.inf)
    # Reject constant patches, allowing for floating-point cancellation.
    tolerance = 1e-12 * (searches**2).sum(axis=(1, 2), keepdims=True)
    np.divide(numerator, denom, out=scores, where=(energy > 0) & (local > tolerance))
    np.minimum(scores, 1.0, out=scores)
    return scores


def _peak(scores, radius):
    """Locate the maximum and fit a parabola separately along each axis."""
    batch, side, _ = scores.shape
    row = np.arange(batch)
    z, x = np.divmod(scores.reshape(batch, -1).argmax(axis=1), side)
    peak = scores[row, z, x]
    good = ((peak >= MIN_NCC) & (z > 0) & (x > 0)
            & (z < side-1) & (x < side-1))
    # A peak at the search boundary cannot be bracketed for interpolation.
    row, z, x = row[good], z[good], x[good]
    middle = peak[good]

    def correction(left, right):
        # An exact intensity match up to gain and offset already attains
        # the theoretical maximum. Fitting it would bias zero motion.
        fit = 0.5 * (right - left) / (2 * middle - left - right)
        return np.where(middle >= 1 - 1e-6, 0.0, fit)

    with np.errstate(invalid="ignore", divide="ignore"):
        dz = z - radius + correction(scores[row, z-1, x], scores[row, z+1, x])
        dx = x - radius + correction(scores[row, z, x-1], scores[row, z, x+1])
    usable = np.isfinite(dz) & np.isfinite(dx)
    return row[usable], dz[usable], dx[usable], middle[usable]


def _grid(shape, stride):
    return np.mgrid[0:shape[0]:stride, 0:shape[1]:stride].astype(np.int32)


def _prediction(coarse, coords):
    """Bilinear interpolation using only accepted coarse measurements."""
    locations = coords / COARSE[1]

    def sample(values):
        return ndimage.map_coordinates(values, locations, order=1, mode="nearest")

    weights = sample(np.isfinite(coarse[2]).astype(np.float32))
    offsets = np.stack([sample(np.nan_to_num(channel)) for channel in coarse[:2]])
    # When the coarse support is missing, start the fine pass at zero lag.
    np.divide(offsets, weights, out=offsets, where=weights > 0)
    return np.rint(offsets).astype(np.int32)


def _pass(a, b, mask, params, coarse=None):
    side, stride, radius = params
    search = side + 2 * radius
    coords = _grid(a.shape, stride)
    result = np.full((3, *coords.shape[1:]), np.nan, dtype=np.float32)
    if min(a.shape) < search:
        return result
    origin = coords - side // 2
    target = coords - search // 2
    if coarse is not None:
        target += _prediction(coarse, coords)

    # Require complete support for both patches. Outside-sector values,
    # interpolation gaps and any NaNs must never contribute to the peak.
    bounds = np.array(a.shape, dtype=np.int32)[:, None, None]
    inside = ((origin >= 0) & (origin + side <= bounds)
              & (target >= 0) & (target + search <= bounds)).all(axis=0)
    i, j = np.nonzero(inside)
    source_windows = sliding_window_view(a, (side, side))
    target_windows = sliding_window_view(b, (search, search))
    source_ok = sliding_window_view(mask & np.isfinite(a), (side, side))
    target_ok = sliding_window_view(mask & np.isfinite(b), (search, search))
    sz, sx = origin[:, i, j]
    tz, tx = target[:, i, j]
    keep = (source_ok[sz, sx].all(axis=(1, 2))
            & target_ok[tz, tx].all(axis=(1, 2)))
    i, j = i[keep], j[keep]
    for start in range(0, i.size, 256):
        ii, jj = i[start:start+256], j[start:start+256]
        sz, sx = origin[:, ii, jj]
        tz, tx = target[:, ii, jj]
        scores = _ncc(source_windows[sz, sx], target_windows[tz, tx])
        valid, dz, dx, peak = _peak(scores, radius)
        indices = (ii[valid], jj[valid])
        result[0][indices] = dz + (tz - sz + radius)[valid]
        result[1][indices] = dx + (tx - sx + radius)[valid]
        result[2][indices] = peak
    return result


def track(a, b, mask, step_mm):
    """Track real, linear envelopes from frame a to b on a square grid.

    Input arrays use (depth, lateral) order. Output coordinates refer to
    zero-based pixels in a. Positive dx is rightward and positive dz is
    toward increasing depth. The displacement is in mm per frame pair.
    Rejected vectors have NaN displacement and NCC. NCC is measured at
    the integer maximum, prior to the subpixel displacement adjustment.
    """
    if np.iscomplexobj(a) or np.iscomplexobj(b):
        raise ValueError("Pass real envelopes, e.g. abs(IQ)")
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    mask = np.asarray(mask, dtype=bool)
    if a.ndim != 2 or b.shape != a.shape or mask.shape != a.shape:
        raise ValueError("Expected identically shaped 2D envelopes and mask")
    if not np.isfinite(step_mm) or step_mm <= 0:
        raise ValueError("step_mm must be a finite positive pixel spacing")
    coarse = _pass(a, b, mask, COARSE)
    dz, dx, ncc = _pass(a, b, mask, FINE, coarse)
    z, x = _grid(a.shape, FINE[1])
    return dict(x_px=x, z_px=z, dx_mm=dx*step_mm, dz_mm=dz*step_mm, ncc=ncc)
