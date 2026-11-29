"""Batched extended-phase-graph (EPG) simulation of inversion-prepared MRF-FISP."""
import torch

from .tissues import DT, CD


def _as(x):
    return torch.as_tensor(x, dtype=DT)


def epg_fisp(flips, T1, T2, TR=10.0, TE=3.0, TI=10.0, b1=None, n_states=60, M0=1.0, mz0=1.0,
             return_mz=False):
    """Simulate an inversion-prepared MRF-FISP train with EPG.

    Each TR: RF pulse (about x) -> relax TE -> record F+[0] -> relax TR-TE -> one dephasing cycle.

    Parameters
    ----------
    flips : (S, N) tensor
        Flip angles in degrees, one train per row.
    T1, T2 : (S, Q) tensors
        Relaxation times in ms. Every row is simulated with the matching train; Q tissues per train.
    TR : float or (N,) array
        Repetition time in ms; a sequence of N values gives a variable-TR train.
    TE, TI : float
        Echo time and inversion-to-first-pulse delay, in ms.
    b1 : (S, Q) tensor or None
        Transmit-field scaling of the flip angles (1 = nominal).
    n_states : int
        Number of dephasing orders kept. 60 gives errors below 1e-7 for brain tissue at TR = 10 ms.
    M0 : float
        Equilibrium magnetization.
    mz0 : float
        Longitudinal magnetization just before the inversion pulse, as a fraction of M0.
    return_mz : bool
        Also return the longitudinal magnetization Z[0] after the last TR.

    Returns
    -------
    (S, Q, N) complex tensor, and (S, Q) real tensor if return_mz.
    """
    flips = _as(flips)
    T1, T2 = _as(T1), _as(T2)
    S, N = flips.shape
    Q = T1.shape[1]
    R1, R2 = T1.reshape(-1, 1), T2.reshape(-1, 1)
    B = R1.shape[0]
    TRv = _as(TR).reshape(-1)
    TRv = TRv.expand(N) if TRv.numel() == 1 else TRv
    if TRv.numel() != N:
        raise ValueError(f"TR has {TRv.numel()} values but the train has {N} pulses")
    if bool((TRv <= TE).any()):
        raise ValueError("every TR must be longer than TE")
    b1 = torch.ones(S, Q, dtype=DT) if b1 is None else _as(b1)
    a_all = torch.deg2rad(flips).repeat_interleave(Q, dim=0) * b1.reshape(-1, 1)

    def relax(Fp, Fm, Z, t):
        E1, E2 = torch.exp(-t / R1), torch.exp(-t / R2)
        Z = Z * E1
        Z = torch.cat([Z[:, :1] + M0 * (1 - E1), Z[:, 1:]], 1)
        return Fp * E2, Fm * E2, Z

    Fp = torch.zeros(B, n_states, dtype=CD)
    Fm = torch.zeros_like(Fp)
    Z = torch.cat([-mz0 * M0 * torch.ones(B, 1, dtype=DT), torch.zeros(B, n_states - 1, dtype=DT)], 1).to(CD)
    Fp, Fm, Z = relax(Fp, Fm, Z, TI)
    out = []
    for n in range(N):
        a = a_all[:, n:n + 1]
        c2, s2, sa, ca = torch.cos(a / 2) ** 2, torch.sin(a / 2) ** 2, torch.sin(a), torch.cos(a)
        Fp, Fm, Z = (c2 * Fp + s2 * Fm - 1j * sa * Z,
                     s2 * Fp + c2 * Fm + 1j * sa * Z,
                     -0.5j * sa * Fp + 0.5j * sa * Fm + ca * Z)
        Fp, Fm, Z = relax(Fp, Fm, Z, TE)
        out.append(Fp[:, 0].clone())          # copy: a view would keep every full state alive
        Fp, Fm, Z = relax(Fp, Fm, Z, TRv[n] - TE)
        Fp = torch.cat([torch.conj(Fm[:, 1:2]), Fp[:, :-1]], 1)
        Fm = torch.cat([Fm[:, 1:], torch.zeros_like(Fm[:, :1])], 1)
    sig = torch.stack(out, 1).reshape(S, Q, N)
    if return_mz:
        return sig, Z[:, 0].real.reshape(S, Q)
    return sig


def epg_periodic(flips, T1, T2, Trec=0.0, **kw):
    """Signal in the periodic steady state of a train repeated after a recovery delay.

    One repetition = inversion -> TI -> train -> Trec (ms); residual transverse magnetization is
    assumed spoiled before the next inversion. The EPG is affine in the pre-inversion Mz, so the
    steady state follows in closed form from two simulations. Accepts the same keywords as epg_fisp.
    """
    s1, z1 = epg_fisp(flips, T1, T2, mz0=1.0, return_mz=True, **kw)
    s0, z0 = epg_fisp(flips, T1, T2, mz0=0.0, return_mz=True, **kw)
    E = torch.exp(-_as(Trec) / _as(T1))
    m = (1 - E + E * z0) / (1 - E * (z1 - z0))
    return s0 + m[..., None] * (s1 - s0)
