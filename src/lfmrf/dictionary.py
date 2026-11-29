"""Dictionary generation and matching."""
import numpy as np
import torch

from .tissues import DT
from .epg import epg_fisp
from .sliceprofile import apply_profile


def make_dictionary(flips, T1_range=(100, 5000), T2_range=(20, 2500), step=0.015, b1_values=(1.0,),
                    chunk=4000, profile=None, **kw):
    """Simulate normalized fingerprints on a log-spaced (T1, T2[, B1]) grid with T2 < T1.

    step is the relative grid spacing (0.01 = 1%). Extra keywords (TR, TE, TI, n_states) go to epg_fisp.
    profile: optional SliceProfile; atoms are then integrated over the slice (chunks shrink accordingly).
    Returns D (M, N) complex unit-norm atoms and the parameter vectors T1v, T2v, B1v (M,).
    """
    flips = torch.as_tensor(flips, dtype=DT).reshape(-1)
    T1g = np.exp(np.arange(np.log(T1_range[0]), np.log(T1_range[1]), np.log1p(step)))
    T2g = np.exp(np.arange(np.log(T2_range[0]), np.log(T2_range[1]), np.log1p(step)))
    T1m, T2m, B1m = np.meshgrid(T1g, T2g, np.asarray(b1_values, float), indexing="ij")
    keep = T2m < T1m
    T1v, T2v, B1v = (torch.tensor(x[keep], dtype=DT) for x in (T1m, T2m, B1m))
    if profile is not None:
        chunk = max(1, chunk // len(profile.weights))
    D = []
    with torch.no_grad():
        for i in range(0, len(T1v), chunk):
            sl = slice(i, i + chunk)
            if profile is None:
                D.append(epg_fisp(flips[None], T1v[sl][None], T2v[sl][None], b1=B1v[sl][None], **kw)[0])
            else:
                D.append(apply_profile(epg_fisp, profile, flips[None], T1v[sl][None], T2v[sl][None],
                                       b1=B1v[sl][None], **kw)[0])
    D = torch.cat(D)
    return D / torch.linalg.norm(D, dim=1, keepdim=True), T1v, T2v, B1v


def match(signals, D, *params, chunk=256):
    """Return, for each signal row, the parameters of the atom with the largest |inner product|."""
    Dc = torch.conj(D).T
    idx = torch.cat([torch.argmax(torch.abs(signals[i:i + chunk] @ Dc), dim=1)
                     for i in range(0, signals.shape[0], chunk)])
    return [p[idx] for p in params]
