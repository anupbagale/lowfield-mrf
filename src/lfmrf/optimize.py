"""Flip-angle train parametrization and CRB-based optimization."""
import numpy as np
import torch

from .tissues import DT, field_tissues
from .crb import crb


def flips_from_ctrl(ctrl, N, amax=90.0, rms_max=None):
    """Map control points (S, K) to smooth flip trains (S, N) in [0, amax] degrees.

    rms_max optionally caps the RMS flip angle (a simple RF-power / SAR constraint) by uniform scaling.
    """
    x = torch.nn.functional.interpolate(ctrl[:, None], size=N, mode="linear", align_corners=True)[:, 0]
    f = amax * torch.sigmoid(x)
    if rms_max is not None:
        rms = torch.sqrt((f ** 2).mean(1, keepdim=True))
        f = f * torch.clamp(rms_max / rms, max=1.0)
    return f


def sinusoidal_schedule(N, lobe=100, lo=10.0, hi=60.0):
    """A generic MRF-FISP-style train: half-sine lobes between lo and hi degrees. Shape (1, N)."""
    n = np.arange(N)
    return torch.tensor(lo + (hi - lo) * np.abs(np.sin(np.pi * n / lobe)), dtype=DT)[None]


def _tissues(B0, T1, T2):
    if T1 is None or T2 is None:
        return field_tissues(B0)
    return torch.as_tensor(T1, dtype=DT), torch.as_tensor(T2, dtype=DT)


def optimize(B0=0.05, N=100, T1=None, T2=None, n_starts=4, K=None, iters=400, lr=0.08, amax=90.0,
             rms_max=None, with_b1=False, seed=0, TR=10.0, TE=3.0, TI=10.0, n_states=60, profile=None,
             verbose=False):
    """Optimize a single-shot MRF-FISP flip train for precise T1/T2 estimation.

    Minimizes the sum over tissues of (rCRB_T1^2 + rCRB_T2^2) with Adam from several random starts.
    Tissues default to white and gray matter at field B0; pass T1/T2 (ms) to use your own.
    profile: optional SliceProfile, to design for the slice-integrated signal of a 2D acquisition.

    Returns
    -------
    flips : (N,) tensor in degrees (best start)
    info : dict with per-start final losses ('loss_starts'), the loss history and the best index
    """
    gen = torch.Generator().manual_seed(seed)
    K = K or max(8, N // 10)
    T1, T2 = _tissues(B0, T1, T2)
    ctrl = (0.8 * torch.randn(n_starts, K, generator=gen, dtype=DT)).requires_grad_(True)
    opt = torch.optim.Adam([ctrl], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr * 0.05)
    kw = dict(TR=TR, TE=TE, TI=TI, n_states=n_states, profile=profile)
    hist = []
    for it in range(iters):
        opt.zero_grad()
        r = crb(flips_from_ctrl(ctrl, N, amax, rms_max), T1, T2, with_b1=with_b1, **kw)
        per_start = (r["T1"] ** 2 + r["T2"] ** 2).sum(1)
        per_start.sum().backward()
        opt.step()
        sched.step()
        hist.append(per_start.detach().numpy().copy())
        if verbose and it % 100 == 0:
            print(f"iter {it}: {np.round(hist[-1], 4)}")
    with torch.no_grad():
        f = flips_from_ctrl(ctrl, N, amax, rms_max)
        r = crb(f, T1, T2, with_b1=with_b1, **kw)
        per_start = (r["T1"] ** 2 + r["T2"] ** 2).sum(1)
    best = int(torch.argmin(per_start))
    return f[best].detach(), {"loss_starts": per_start.numpy(), "best": best, "hist": np.array(hist)}


def optimize_periodic(B0=0.05, N=100, T1=None, T2=None, n_starts=3, K=None, iters=300, lr=0.08,
                      amax=90.0, rms_max=None, seed=0, TR=10.0, TE=3.0, TI=10.0, n_states=60,
                      trec_init=500.0, profile=None, verbose=False, trec_fixed=None, segments=None):
    """Jointly optimize the flip train and recovery delay of a segmented (repeated) acquisition.

    Objective: (sum of relative CRB variances) x (segment duration in s) in the periodic steady state.
    trec_fixed: keep the recovery delay at this value (ms) and optimize only the flip angles.
    segments: None uses epg_periodic (as in the original study); "auto" or an integer uses
    epg_segmented, which carries the longitudinal states from train to train (see crb).

    Returns
    -------
    flips : (N,) tensor in degrees, trec : recovery delay in ms, info : dict
    """
    gen = torch.Generator().manual_seed(seed)
    K = K or max(8, N // 10)
    T1, T2 = _tissues(B0, T1, T2)
    ctrl = (0.8 * torch.randn(n_starts, K, generator=gen, dtype=DT)).requires_grad_(True)
    log_trec = torch.full((n_starts,), float(np.log(trec_fixed if trec_fixed is not None else trec_init)),
                          dtype=DT, requires_grad=trec_fixed is None)
    opt = torch.optim.Adam([ctrl, log_trec] if trec_fixed is None else [ctrl], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr * 0.05)
    kw = dict(TR=TR, TE=TE, TI=TI, n_states=n_states, profile=profile, segments=segments)
    for it in range(iters):
        opt.zero_grad()
        f = flips_from_ctrl(ctrl, N, amax, rms_max)
        trec = torch.exp(log_trec)
        losses = []
        for s in range(n_starts):
            r = crb(f[s:s + 1], T1, T2, Trec=trec[s], **kw)
            losses.append((r["T1"] ** 2 + r["T2"] ** 2).sum() * (TI + N * TR + trec[s]) / 1000.0)
        losses = torch.stack(losses)
        losses.sum().backward()
        opt.step()
        sched.step()
        if verbose and it % 100 == 0:
            print(f"iter {it}: {losses.detach().numpy().round(3)}  Trec {trec.detach().numpy().round()}")
    losses = losses.detach()
    best = int(torch.argmin(losses))
    with torch.no_grad():
        f = flips_from_ctrl(ctrl, N, amax, rms_max)[best]
        trec = float(torch.exp(log_trec[best]))
    return f, trec, {"loss_starts": losses.numpy(), "trec_starts": torch.exp(log_trec).detach().numpy(),
                     "best": best}
