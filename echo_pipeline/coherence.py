"""Original-paper coherence factors for the 31-angle diverging-wave pipeline.

Khetan & Mertz, Ultrasonics (2025), doi:10.1016/j.ultras.2025.107573,
equations (3)-(4). Input axes are [transmission, receiver, pixel].
"""

import numpy as np
import torch


REFERENCES = {
    "DAS": dict(status="implemented", equation="unweighted mean of aligned complex signals"),
    "CF": dict(status="primary_equations_verified",
        name="angle-domain coherence factor for CPWC",
        doi="10.1016/j.compbiomed.2019.03.022", equations=[5, 6]),
    "DCF": dict(status="primary_equations_verified",
                name="Dynamic Coherence Factor",
                doi="10.1016/j.compbiomed.2019.03.022", equations=[12, 13, 14, 15, 16],
                implementation_notes=["complex magnitude variance", "per-frame max normalization"]),
    "JCF": dict(status="primary_equations_verified", alpha=2,
                doi="10.1016/j.ultras.2025.107573",
                equations=[3, 4],
                application="diverging-wave extension requires validation"),
}


def require_method(method):
    if method not in REFERENCES:
        raise ValueError("Unknown beamforming method " + method)
    if method != "DAS" and REFERENCES[method]["status"] != "primary_equations_verified":
        raise NotImplementedError(method + " requires original full-text equation verification")


def combine(s, method, factors=None, angles_deg=None):
    """Combine one full image for DCF. JCF weights precede summation.

    With alpha=2, equation (4) factorizes exactly into row and column
    coherence, avoiding an explicit four-index intermediate. No conjugate
    is introduced inside the original numerator's signal product.
    """
    require_method(method)
    if s.ndim != 3 or not torch.is_complex(s):
        raise ValueError("Expected complex [transmission, receiver, pixel] signals")
    if method == "DAS":
        return s.mean(dim=(0, 1))
    m, n, _ = s.shape
    if method in ("CF", "DCF"):
        return angle_output(s.mean(dim=1), method, angles_deg, factors=factors)
    power = s.abs().square()
    row_den = n * power.sum(dim=1)
    col_den = m * power.sum(dim=0)
    tiny = torch.finfo(power.dtype).tiny
    row = s.sum(dim=1).abs().square() / row_den.clamp_min(tiny)
    col = s.sum(dim=0).abs().square() / col_den.clamp_min(tiny)
    if factors is not None:
        factors.update(transmit_factor=row, receive_factor=col)
    weights = row[:, None, :] * col[None, :, :]
    return (s * weights).mean(dim=(0, 1))


def coherence(y):
    """Wang (5) or (15), evaluated on the supplied angle window."""
    denominator = len(y) * y.abs().square().sum(dim=0)
    return (y.sum(dim=0).abs().square() / denominator.clamp_min(
        torch.finfo(denominator.dtype).tiny)).clamp(0, 1)


def angle_output(y, method, angles_deg=None, valid=None, factors=None):
    """Wang (5)-(6), (12)-(16). y is [angle, pixel] after receiver averaging.

    DCF needs all pixels of a frame together, including the support mask.
    The complex variance and valid-frame maximum are project conventions.
    """
    if valid is not None:
        y = torch.where(valid, y, 0)
    full = y.mean(0)
    if method == 'CF':
        weight = coherence(y)
    elif method == 'DCF':
        angles = np.asarray(angles_deg, dtype=float)
        if (angles.shape != (31,) or len(y) != 31 or
                not np.allclose(np.sort(angles), np.arange(-30, 31, 2), rtol=0, atol=1e-6)):
            raise ValueError('DCF expects 31 unique steering angles from -30 to 30 degrees')
        sigma = (y - full).abs().square().mean(0).sqrt()
        norm = sigma / sigma.max().clamp_min(torch.finfo(sigma.dtype).tiny)
        delta = (1 - norm).square()
        radius = (delta * 15.5).floor().clamp(2, 15).long()
        ordered = y.index_select(0, torch.as_tensor(np.argsort(angles), device=y.device))
        weight = torch.zeros_like(sigma)
        for r in range(2, 16):
            local = coherence(ordered[15-r:16+r])
            weight = torch.where(radius == r, local, weight)
        if factors is not None:
            factors.update(dcf_sigma=sigma, dcf_delta=delta, dcf_R=radius)
    else:
        raise ValueError('Expected CF or DCF')
    if factors is not None:
        factors['coherence_factor'] = weight
        if valid is not None:
            for key in factors:
                factors[key] = torch.where(valid, factors[key], 0)
    return full * weight
