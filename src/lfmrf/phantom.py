"""A procedural 2D digital brain phantom and voxel-wise MRF simulation."""
import numpy as np
import torch

from .tissues import DT, CSF, TISSUES
from .epg import epg_fisp
from .dictionary import make_dictionary, match

LABELS = {0: "background", 1: "CSF", 2: "GM", 3: "WM"}
PROTON_DENSITY = {1: 1.0, 2: 0.80, 3: 0.69}


def brain_phantom(n=128):
    """Label image (n, n): 0 background, 1 CSF, 2 gray matter, 3 white matter.

    Outer CSF, a sulcated cortical ribbon, white matter, two lateral ventricles and two deep gray nuclei.
    """
    y, x = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    lab = np.zeros((n, n), int)
    head = (x / 0.80) ** 2 + (y / 0.92) ** 2
    th = np.arctan2(y, x)
    wav = 0.035 * np.sin(14 * th) + 0.02 * np.sin(23 * th + 1)
    lab[head < 1.0] = 1
    lab[head < (0.90 + wav) ** 2] = 2
    lab[head < (0.72 + 0.8 * wav) ** 2] = 3
    for cx in (-0.12, 0.12):
        lab[((x - cx) / 0.07) ** 2 + ((y + 0.05) / 0.28) ** 2 < 1] = 1
    for cx in (-0.30, 0.30):
        lab[((x - cx) / 0.10) ** 2 + ((y - 0.05) / 0.13) ** 2 < 1] = 2
    return lab


def phantom_maps(lab, B0=0.05):
    """True T1, T2 (ms) and proton-density maps for a label image at field B0."""
    t = TISSUES[B0]
    props = {1: CSF, 2: t["GM"], 3: t["WM"]}
    T1 = np.zeros(lab.shape); T2 = np.zeros(lab.shape); PD = np.zeros(lab.shape)
    for k, (t1, t2) in props.items():
        T1[lab == k], T2[lab == k], PD[lab == k] = t1, t2, PROTON_DENSITY[k]
    return T1, T2, PD


def simulate_and_match(flips, lab, B0=0.05, sigma=0.02, seed=0, dictionary=None,
                       T1_range=(100, 5000), T2_range=(20, 2500), step=0.015, **kw):
    """Simulate noisy voxel fingerprints for a label image and estimate T1/T2 maps by matching.

    dictionary: optional (D, T1v, T2v, B1v) from make_dictionary; otherwise one is built from
    T1_range, T2_range and step. Keywords (TR, TE, TI, n_states) go to the simulator.
    Returns (T1_map, T2_map) with NaN outside the head.
    """
    T1t, T2t, PD = phantom_maps(lab, B0)
    flips = torch.as_tensor(flips, dtype=DT).reshape(-1)
    D, T1v, T2v, _ = dictionary or make_dictionary(flips, T1_range, T2_range, step=step, **kw)
    gen = torch.Generator().manual_seed(seed)
    idx = np.flatnonzero(lab > 0)
    fp = {}
    with torch.no_grad():
        for k in np.unique(lab[lab > 0]):
            m = lab == k
            fp[k] = epg_fisp(flips[None], torch.tensor([[T1t[m][0]]], dtype=DT),
                             torch.tensor([[T2t[m][0]]], dtype=DT), **kw)[0, 0]
    sig = torch.stack([PD.flat[i] * fp[lab.flat[i]] for i in idx])
    noise = torch.randn(sig.shape, generator=gen, dtype=DT) + 1j * torch.randn(sig.shape, generator=gen, dtype=DT)
    T1e, T2e = match(sig + sigma * noise, D, T1v, T2v)
    a = np.full(lab.shape, np.nan); b = np.full(lab.shape, np.nan)
    a.flat[idx] = T1e.numpy(); b.flat[idx] = T2e.numpy()
    return a, b
