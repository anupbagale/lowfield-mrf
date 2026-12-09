"""Cramer-Rao bound (CRB) of T1/T2 estimation for MRF trains."""
import numpy as np
import torch

from .tissues import DT
from functools import partial

from .epg import epg_fisp, epg_periodic, epg_segmented
from .sliceprofile import apply_profile


def crb(flips, T1, T2, sigma=1.0, with_b1=False, Trec=None, profile=None, h=1e-4, segments=None, **kw):
    """Relative CRB standard deviations of T1 and T2 for every train and tissue.

    Unknowns: T1, T2, complex M0 (magnitude and phase), and B1 if ``with_b1``.
    The Jacobian uses central finite differences, so the result is differentiable with respect to
    the flip angles (it agrees with automatic differentiation to ~1e-11).

    Parameters
    ----------
    flips : (S, N) tensor of flip angles in degrees
    T1, T2 : (P,) tensors of tissue values in ms, shared by all trains
    sigma : noise standard deviation per real/imaginary component, relative to M0
    with_b1 : also treat the transmit scaling B1 as unknown
    Trec : None for a single train from equilibrium; a recovery delay in ms for the periodic
           steady state of a repeated (segmented) acquisition
    segments : with Trec, None uses epg_periodic (Z[0]-only carry-over, as in the original study); an
               integer uses epg_segmented with that many extra trains (longitudinal states carried over)
    profile : optional lfmrf.sliceprofile.SliceProfile; the signal is then integrated over the slice
    **kw : TR, TE, TI, n_states passed to the simulator

    Returns
    -------
    dict with 'T1' and 'T2' (S, P) tensors of sigma_T1/T1 and sigma_T2/T2 (and 'B1' if requested).
    """
    flips = torch.as_tensor(flips, dtype=DT)
    T1, T2 = torch.as_tensor(T1, dtype=DT), torch.as_tensor(T2, dtype=DT)
    S, P = flips.shape[0], T1.numel()
    one = torch.ones(P, dtype=DT)
    cols = [(T1, T2, one), (T1 * (1 + h), T2, one), (T1 * (1 - h), T2, one),
            (T1, T2 * (1 + h), one), (T1, T2 * (1 - h), one)]
    if with_b1:
        cols += [(T1, T2, one * (1 + h)), (T1, T2, one * (1 - h))]
    t1 = torch.cat([c[0] for c in cols]).expand(S, -1)
    t2 = torch.cat([c[1] for c in cols]).expand(S, -1)
    bb = torch.cat([c[2] for c in cols]).expand(S, -1)
    if Trec is None:
        sim, extra = epg_fisp, {}
    elif segments is None:
        sim, extra = epg_periodic, {"Trec": Trec}
    else:
        sim, extra = partial(epg_segmented, segments=segments), {"Trec": Trec}
    if profile is None:
        sig = sim(flips, t1, t2, b1=bb, **extra, **kw)
    else:
        sig = apply_profile(sim, profile, flips, t1, t2, b1=bb, **extra, **kw)
    sig = sig.reshape(S, len(cols), P, -1)
    s0 = sig[:, 0]
    J = [(sig[:, 1] - sig[:, 2]) / (2 * h * T1[None, :, None]),
         (sig[:, 3] - sig[:, 4]) / (2 * h * T2[None, :, None]), s0, 1j * s0]
    if with_b1:
        J.append((sig[:, 5] - sig[:, 6]) / (2 * h))
    J = torch.stack(J, -1)
    F = torch.real(torch.conj(J).transpose(-1, -2) @ J) / sigma ** 2
    var = torch.diagonal(torch.linalg.inv(F), dim1=-2, dim2=-1)
    res = {"T1": torch.sqrt(var[..., 0]) / T1, "T2": torch.sqrt(var[..., 1]) / T2}
    if with_b1:
        res["B1"] = torch.sqrt(var[..., 4])
    return res


def cost(flips, T1, T2, **kw):
    """Sum over tissues of relative CRB variances of T1 and T2 (sigma = 1), one value per train."""
    r = crb(flips, T1, T2, **kw)
    return (r["T1"] ** 2 + r["T2"] ** 2).sum(-1)


def efficiency(rel_std, N, TR=10.0, extra_ms=0.0):
    """Relative std x sqrt(scan time in s). Lower is better; comparable across train lengths."""
    return rel_std * np.sqrt((N * TR + extra_ms) / 1000.0)
