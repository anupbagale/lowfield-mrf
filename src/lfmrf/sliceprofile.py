"""Slice profiles of slice-selective excitations, and slice-integrated MRF signals.

A slice-selective sinc pulse does not give the nominal flip angle everywhere in the slice: the
centre receives roughly the nominal angle, the edges less, and some signal comes from outside the
nominal slice. The measured MRF signal is the sum over all positions. Ignoring this biases T1/T2
estimates (a well-known effect in 2D MRF).

The profile is obtained by a Bloch simulation of the RF waveform with its slice-selection gradient.
For every nominal flip angle on a grid, the effective flip angle at each position z is
arctan2(|Mxy|, Mz) for magnetization that starts along z. During the MRF train, each position is then
simulated with its own effective flip angles, and the signals are summed with quadrature weights.
The rotation axis and the through-slice phase are not modelled (only the effective flip angle), the
usual approximation in MRF slice-profile correction.
"""
from dataclasses import dataclass

import numpy as np
import torch

from .tissues import DT


def sinc_waveform(duration=1.6e-3, tbw=4.0, apodization=0.5, dwell=1e-6):
    """Normalized sinc RF waveform as built by pypulseq.make_sinc_pulse.

    Returns the sample times relative to the pulse centre (s) and the waveform scaled to a 1 rad
    flip angle, in Hz (i.e. gamma*B1/2pi), plus the slice-selection bandwidth in Hz.
    """
    n = int(round(duration / dwell))
    tt = (np.arange(1, n + 1) - 0.5) * dwell - duration / 2
    window = 1 - apodization + apodization * np.cos(2 * np.pi * tt / duration)
    bw = tbw / duration
    sig = window * np.sinc(bw * tt)
    sig = sig / (np.sum(sig) * dwell * 2 * np.pi)            # 1 rad flip at the slice centre
    return tt, sig, bw


def _bloch_excite(rf_hz, dwell, dfreq_hz):
    """Rotate M = (0, 0, 1) through an RF waveform (Hz, along x) at off-resonances dfreq_hz (Z,).

    Returns M (Z, 3) at the end of the pulse (in the rotating frame).
    """
    Z = dfreq_hz.size
    M = np.zeros((Z, 3)); M[:, 2] = 1.0
    for b1 in rf_hz:
        w = 2 * np.pi * dwell * np.stack([np.full(Z, b1), np.zeros(Z), dfreq_hz], 1)   # rotation vectors
        th = np.linalg.norm(w, axis=1, keepdims=True)
        k = np.divide(w, th, out=np.zeros_like(w), where=th > 0)
        c, s = np.cos(th), np.sin(th)
        # Rodrigues rotation; the effective flip depends only on Mz, which the handedness convention does not change
        M = M * c + np.cross(k, M) * s + k * np.sum(k * M, 1, keepdims=True) * (1 - c)
    return M


@dataclass
class SliceProfile:
    """Effective flip angles across a slice, tabulated against the nominal flip angle.

    alpha_grid : (A,) nominal flip angles in degrees
    ratio      : (A, Z) effective / nominal flip angle at each position
    z          : (Z,) positions from the slice centre (m), one half of a symmetric profile
    weights    : (Z,) quadrature weights over the full slice, normalized by the nominal thickness
    """
    alpha_grid: np.ndarray
    ratio: np.ndarray
    z: np.ndarray
    weights: np.ndarray
    thickness: float

    def effective_flips(self, flips):
        """Effective flip angles (S, Z, N) for nominal trains (S, N), linear in the table (differentiable)."""
        flips = torch.as_tensor(flips, dtype=DT)
        grid = torch.as_tensor(self.alpha_grid, dtype=DT)
        ratio = torch.as_tensor(self.ratio, dtype=DT)                     # (A, Z)
        step = float(grid[1] - grid[0])
        x = torch.clamp(flips / step, 0, len(grid) - 1 - 1e-9)
        i0 = torch.floor(x).long()
        w = (x - i0)[..., None]
        r = ratio[i0] * (1 - w) + ratio[i0 + 1] * w                      # (S, N, Z)
        return (flips[..., None] * r).permute(0, 2, 1)

    def flip_at_centre(self, alpha):
        return float(np.interp(alpha, self.alpha_grid, self.ratio[:, 0]) * alpha)


def sinc_slice_profile(duration=1.6e-3, tbw=4.0, apodization=0.5, thickness=8e-3, extent=1.5, n_pos=40,
                       alpha_max=180.0, alpha_step=2.5, dwell=2e-6):
    """Slice profile of the sinc excitation used by lfmrf.pulseq.build_mrf_seq (same defaults).

    extent : half-width of the simulated region in units of the slice thickness (1.5 = 3 slices)
    n_pos  : positions on one half of the (symmetric) profile; Gauss-Legendre quadrature
    """
    tt, sig, bw = sinc_waveform(duration, tbw, apodization, dwell)
    grad_hz_per_m = bw / thickness                                   # slice-selection gradient, Hz/m
    # Gauss-Legendre nodes on [0, extent * thickness]; mirrored for the other half
    x, wq = np.polynomial.legendre.leggauss(n_pos)
    zmax = extent * thickness
    z = (x + 1) / 2 * zmax
    weights = wq * zmax / 2 * 2 / thickness                          # x2 for the mirror half
    grid = np.arange(0.0, alpha_max + alpha_step / 2, alpha_step)
    ratio = np.ones((grid.size, n_pos))
    for a, alpha in enumerate(grid):
        if alpha == 0:
            continue
        M = _bloch_excite(sig * np.deg2rad(alpha), dwell, grad_hz_per_m * z)
        eff = np.degrees(np.arctan2(np.hypot(M[:, 0], M[:, 1]), M[:, 2]))
        ratio[a] = eff / alpha
    ratio[0] = ratio[1]                                               # small-tip limit for alpha -> 0
    return SliceProfile(grid, ratio, z, weights, thickness)


def flat_profile():
    """A profile with exactly the nominal flip angle everywhere (equivalent to no slice profile)."""
    grid = np.array([0.0, 180.0])
    return SliceProfile(grid, np.ones((2, 1)), np.zeros(1), np.ones(1), 1.0)


def apply_profile(sim, profile, flips, T1, T2, b1=None, **kw):
    """Slice-integrated signal: run ``sim`` (epg_fisp or epg_periodic) at every position and sum.

    flips (S, N); T1, T2 (S, Q); b1 (S, Q) or None. Returns (S, Q, N).
    """
    flips = torch.as_tensor(flips, dtype=DT)
    T1 = torch.as_tensor(T1, dtype=DT); T2 = torch.as_tensor(T2, dtype=DT)
    S, N = flips.shape
    Q = T1.shape[1]
    eff = profile.effective_flips(flips)                              # (S, Z, N)
    Z = eff.shape[1]
    rep = lambda x: x[:, None].expand(S, Z, Q).reshape(S * Z, Q)
    b1r = None if b1 is None else rep(torch.as_tensor(b1, dtype=DT))
    sig = sim(eff.reshape(S * Z, N), rep(T1), rep(T2), b1=b1r, **kw).reshape(S, Z, Q, -1)
    w = torch.as_tensor(profile.weights, dtype=DT)
    return torch.einsum("szqn,z->sqn", sig, w.to(sig.dtype))
