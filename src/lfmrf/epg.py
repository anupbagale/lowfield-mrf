"""Batched extended-phase-graph (EPG) simulation of inversion-prepared MRF-FISP."""
import numpy as np
import torch

from .tissues import DT, CD


def _as(x):
    return torch.as_tensor(x, dtype=DT)


def epg_fisp(flips, T1, T2, TR=10.0, TE=3.0, TI=10.0, b1=None, n_states=60, M0=1.0, mz0=1.0,
             return_mz=False, z_state=None, return_state=False, inversion="ideal"):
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
    z_state : (S*Q, n_states) tensor or None
        Full longitudinal state Z[k] just before the inversion (replaces mz0). The Z[k>0] states are the
        spatially modulated longitudinal magnetization a previous train leaves behind; transverse
        states are assumed spoiled.
    return_state : bool
        Also return the full longitudinal state Z (S*Q, n_states) after the last TR.
    inversion : "ideal" or "b1"
        "ideal" inverts the longitudinal magnetization exactly. "b1" models a hard (block) inversion pulse
        scaled by the same B1 as the train: Z -> cos(180 deg * b1) Z, with the transverse part spoiled.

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
    if inversion == "ideal":
        inv = -torch.ones(B, 1, dtype=DT)
    elif inversion == "b1":
        inv = torch.cos(torch.pi * b1.reshape(-1, 1))
    else:
        raise ValueError("inversion must be 'ideal' or 'b1'")
    if z_state is None:
        Z = torch.cat([inv * mz0 * M0, torch.zeros(B, n_states - 1, dtype=DT)], 1).to(CD)
    else:
        Z = (inv * torch.as_tensor(z_state).reshape(B, n_states)).to(CD)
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
    if return_state:
        return sig, Z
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


def epg_segmented(flips, T1, T2, Trec=0.0, segments="auto", M0=1.0, tol=1e-3, **kw):
    """Periodic steady state of a segmented scan, including the longitudinal states carried over.

    epg_periodic assumes that only the uniform longitudinal magnetization Z[0] survives from one train
    to the next. But the FISP gradient also leaves spatially modulated longitudinal states Z[k>0]; they
    relax with T1 only, are inverted with the rest, and the next train turns them back into signal.
    When T1 is not short compared with Trec this changes the fingerprint by up to several percent.
    This function starts from the epg_periodic solution and plays `segments` more trains, carrying the
    full longitudinal state across each inversion (transverse states are spoiled). segments="auto"
    plays enough trains for the carried states of the longest T1 to decay below `tol` by T1 relaxation
    alone (a conservative bound; 1 to 40 trains). Returns the signal of the last train (S, Q, N).
    Same keywords as epg_fisp.
    """
    T1t = _as(T1)
    s1, z1 = epg_fisp(flips, T1, T2, mz0=1.0, return_mz=True, M0=M0, **kw)
    s0, z0 = epg_fisp(flips, T1, T2, mz0=0.0, return_mz=True, M0=M0, **kw)
    E = torch.exp(-_as(Trec) / T1t)
    m = (1 - E + E * z0) / (1 - E * (z1 - z0))
    if segments == "auto":
        TR = torch.as_tensor(kw.get("TR", 10.0), dtype=DT).reshape(-1)
        n_pulses = _as(flips).shape[-1]
        period = (float(kw.get("TI", 10.0)) + float(TR.sum() if TR.numel() > 1 else TR * n_pulses)
                  + float(torch.as_tensor(Trec).detach()))
        segments = int(min(40, max(1, np.ceil(-np.log(tol) * float(T1t.detach().max()) / period))))
    if segments <= 0:
        return s0 + m[..., None] * (s1 - s0)
    n_states = kw.get("n_states", 60)
    B = m.numel()
    Z = torch.zeros(B, n_states, dtype=CD)
    Z[:, 0] = (m * M0).reshape(-1)
    E1 = E.reshape(-1, 1)
    for _ in range(segments):
        sig, Z = epg_fisp(flips, T1, T2, z_state=Z, return_state=True, M0=M0, **kw)
        Z = Z * E1
        Z[:, 0] = Z[:, 0] + M0 * (1 - E1[:, 0])
    return sig
