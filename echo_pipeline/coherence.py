"""Original-paper algorithm registry and verified JCF, alpha=2.

Khetan & Mertz, Ultrasonics (2025), doi:10.1016/j.ultras.2025.107573,
equations (3)-(4). Input axes are [transmission, receiver, pixel].
"""

import torch


REFERENCES = {
    "DAS": dict(status="implemented", equation="unweighted mean of aligned complex signals"),
    "CF": dict(status="awaiting_primary_full_text", doi=[
        "10.1109/ULTSYM.1999.849225"], theoretical="10.1121/1.410562",
        cross_check="10.1109/TUFFC.2010.1553"),
    "DCF": dict(status="awaiting_primary_full_text",
                name="Dynamic Coherence Factor",
                doi="10.1016/j.compbiomed.2019.03.022"),
    "JCF": dict(status="primary_equations_verified", alpha=2,
                doi="10.1016/j.ultras.2025.107573",
                equations=[3, 4],
                application="diverging-wave extension requires validation"),
}


def require_method(method):
    if method not in REFERENCES:
        raise ValueError("Unknown beamforming method " + method)
    if REFERENCES[method]["status"] == "awaiting_primary_full_text":
        raise NotImplementedError(method + " requires original full-text equation verification")


def combine(s, method, factors=None):
    """Apply weights before summing. Zero-energy rows/columns get zero weight.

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
