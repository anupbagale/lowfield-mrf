"""Brute-force isochromat Bloch simulation, used as an independent reference for the EPG code."""
import numpy as np


def bloch_isochromats(flips_deg, T1, T2, TR=10.0, TE=3.0, TI=10.0, n_iso=720):
    """Simulate the same MRF-FISP train by tracking n_iso spins spread over one dephasing cycle.

    TR may be a scalar or a sequence of N values (ms).
    Returns the complex signal (N,) in the same phase convention as lfmrf.epg_fisp.
    """
    phis = np.linspace(0, 2 * np.pi, n_iso, endpoint=False)
    M = np.zeros((n_iso, 3))
    M[:, 2] = -1.0

    def relax(M, t):
        E1, E2 = np.exp(-t / T1), np.exp(-t / T2)
        M = M.copy()
        M[:, :2] *= E2
        M[:, 2] = M[:, 2] * E1 + (1 - E1)
        return M

    M = relax(M, TI)
    out = []
    c, s = np.cos(phis), np.sin(phis)
    flips_deg = np.asarray(flips_deg, float)
    TRv = np.broadcast_to(np.asarray(TR, float), flips_deg.shape)
    for fa, tr in zip(flips_deg, TRv):
        a = np.deg2rad(fa)
        R = np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]])
        M = relax(M @ R.T, TE)
        out.append(np.mean(M[:, 0] - 1j * M[:, 1]))
        M = relax(M, tr - TE)
        M[:, 0], M[:, 1] = M[:, 0] * c - M[:, 1] * s, M[:, 0] * s + M[:, 1] * c
    return np.array(out)
