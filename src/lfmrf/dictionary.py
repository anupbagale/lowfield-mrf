"""Dictionary generation and matching."""
import numpy as np
import torch

from .tissues import DT
from functools import partial

from .epg import epg_fisp, epg_segmented
from .sliceprofile import apply_profile


def _simulator(Trec, segments="auto"):
    """epg_fisp for a single train, or the steady state of a segmented scan (Trec in ms, see epg_segmented)."""
    return epg_fisp if Trec is None else partial(epg_segmented, Trec=Trec, segments=segments)


def make_dictionary(flips, T1_range=(100, 5000), T2_range=(20, 2500), step=0.015, b1_values=(1.0,),
                    chunk=4000, profile=None, Trec=None, segments="auto", dtype=None, **kw):
    """Simulate normalized fingerprints on a log-spaced (T1, T2[, B1]) grid with T2 < T1.

    step is the relative grid spacing (0.01 = 1%). Extra keywords (TR, TE, TI, n_states) go to epg_fisp.
    profile: optional SliceProfile; atoms are then integrated over the slice (chunks shrink accordingly).
    Trec: recovery delay (ms) of a segmented scan; atoms are then its steady state (epg_segmented with
    `segments` extra trains, "auto" by default, which includes the longitudinal states carried over).
    dtype: e.g. torch.complex64 to halve the memory of large dictionaries.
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
    sim = _simulator(Trec, segments)
    D = []
    with torch.no_grad():
        for i in range(0, len(T1v), chunk):
            sl = slice(i, i + chunk)
            if profile is None:
                d = sim(flips[None], T1v[sl][None], T2v[sl][None], b1=B1v[sl][None], **kw)[0]
            else:
                d = apply_profile(sim, profile, flips[None], T1v[sl][None], T2v[sl][None], b1=B1v[sl][None], **kw)[0]
            d = d / torch.linalg.norm(d, dim=1, keepdim=True)
            D.append(d if dtype is None else d.to(dtype))
    return torch.cat(D), T1v, T2v, B1v


def match(signals, D, *params, chunk=256):
    """Return, for each signal row, the parameters of the atom with the largest |inner product|."""
    Dc = torch.conj(D).T
    signals = signals.to(D.dtype)
    idx = torch.cat([torch.argmax(torch.abs(signals[i:i + chunk] @ Dc), dim=1)
                     for i in range(0, signals.shape[0], chunk)])
    return [p[idx] for p in params]


def b1_dictionary(flips, b1_range=(0.7, 1.3), b1_step=0.02, T1_range=(100, 5000), T2_range=(20, 2500), step=0.03,
                  **kw):
    """Dictionary with the transmit scaling B1 as a third dimension (B1 values b1_range in b1_step steps).

    Matching against it estimates T1, T2 and B1 together, which removes the bias that flip-angle errors
    cause in a B1 = 1 dictionary. Size grows with the number of B1 values, so the default T1/T2 grid is
    coarser (3%) than for make_dictionary. Returns D, T1v, T2v, B1v.
    """
    b1_values = np.round(np.arange(b1_range[0], b1_range[1] + b1_step / 2, b1_step), 10)
    return make_dictionary(flips, T1_range, T2_range, step=step, b1_values=b1_values, **kw)


def refine(signal, flips, T1, T2, B1=None, profile=None, windows=((0.10, 0.02), (0.02, 0.002), (0.003, 0.0005)),
           max_walk=40, chunk_rows=4000, Trec=None, segments="auto", **kw):
    """Refine a (T1, T2[, B1]) estimate by local grid search, like a least-squares fit.

    Starting from (T1, T2[, B1]), the first window (half-width, step; relative) is moved until the best
    point lies inside it, then the later windows refine around it. With B1=None only T1 and T2 are fitted
    (B1 fixed at 1). profile: optional SliceProfile for the slice-integrated model. Trec, segments: a
    segmented scan's recovery delay (ms), see make_dictionary. Keywords (TR, TE, ...) go to the simulator.
    Returns a tuple of floats with the same number of parameters as given.
    """
    sim = _simulator(Trec, segments)
    flips = torch.as_tensor(flips, dtype=DT).reshape(1, -1)
    signal = torch.as_tensor(signal).reshape(-1)
    fit_b1 = B1 is not None
    est = [float(T1), float(T2)] + ([float(B1)] if fit_b1 else [])

    def best(est, half, stp):
        axes = [e * np.exp(np.arange(-half, half + stp / 2, stp)) for e in est]
        grids = np.meshgrid(*axes, indexing="ij")
        flat = [g.ravel() for g in grids]
        rows = chunk_rows if profile is None else max(1, chunk_rows // len(profile.weights))
        atoms = []
        with torch.no_grad():
            for i in range(0, flat[0].size, rows):
                t1 = torch.tensor(flat[0][i:i + rows], dtype=DT)[None]
                t2 = torch.tensor(flat[1][i:i + rows], dtype=DT)[None]
                b1 = torch.tensor(flat[2][i:i + rows], dtype=DT)[None] if fit_b1 else None
                if profile is None:
                    atoms.append(sim(flips, t1, t2, b1=b1, **kw)[0])
                else:
                    atoms.append(apply_profile(sim, profile, flips, t1, t2, b1=b1, **kw)[0])
        A = torch.cat(atoms)
        A = A / torch.linalg.norm(A, dim=1, keepdim=True)
        k = int(torch.argmax(torch.abs(A @ torch.conj(signal.to(A.dtype)))))
        idx = np.unravel_index(k, grids[0].shape)
        on_edge = any(i in (0, n - 1) for i, n in zip(idx, grids[0].shape))
        return [float(g[idx]) for g in grids], on_edge

    (half, stp), rest = windows[0], windows[1:]
    for _ in range(max_walk):
        est, edge = best(est, half, stp)
        if not edge:
            break
    else:
        raise RuntimeError("refine: the grid walk did not converge; check the starting point")
    for half, stp in rest:
        est, _ = best(est, half, stp)
    return tuple(est)
