"""Published MRF flip-angle / TR patterns, for comparison with optimized designs."""
from importlib import resources

import numpy as np
import torch

from .tissues import DT


def _load(name):
    with resources.files("lfmrf").joinpath("data", name).open("r") as fh:
        return np.loadtxt(fh)


def jiang2015_pattern(N=None):
    """Flip angles and TRs of the MRF-FISP sequence of Jiang et al. (MRM 2015;74:1621-1631).

    1000 pulses: five half-sine flip-angle lobes between 0 and 70 deg (peaks 35, 43, 70, 45, 27 deg)
    and TRs between 11.7 and 14.3 ms (13.1 s in total). The lists come unchanged from the OpenMRF
    project (MIT License; see lfmrf/data/LICENSE-OpenMRF).

    Parameters
    ----------
    N : int or None
        Keep only the first N pulses (default: all 1000).

    Returns
    -------
    flips : (1, N) tensor in degrees, TR : (N,) tensor in ms
    """
    fa, tr = _load("jiang2015_fa.txt"), _load("jiang2015_tr.txt")
    if N is not None:
        if not 1 <= N <= len(fa):
            raise ValueError(f"N must be between 1 and {len(fa)}")
        fa, tr = fa[:N], tr[:N]
    return torch.tensor(fa, dtype=DT)[None], torch.tensor(tr, dtype=DT)
