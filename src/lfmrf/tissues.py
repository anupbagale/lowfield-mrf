"""Brain-tissue relaxation times at several field strengths."""
import numpy as np
import torch

DT = torch.float64
CD = torch.complex128


def _powerlaw(b, b0, v0, b1, v1):
    """Interpolate v(b) assuming v = a * b**p through (b0, v0) and (b1, v1)."""
    p = np.log(v1 / v0) / np.log(b1 / b0)
    return float(v0 * (b / b0) ** p)


#: (T1, T2) in ms for white matter (WM) and gray matter (GM), keyed by field strength in tesla.
TISSUES = {
    0.05: {"WM": (275.0, 102.0), "GM": (327.0, 102.0)},
    0.10: {"WM": (_powerlaw(0.1, 0.05, 275, 0.55, 539), _powerlaw(0.1, 0.05, 102, 0.55, 64)),
           "GM": (_powerlaw(0.1, 0.05, 327, 0.55, 660), _powerlaw(0.1, 0.05, 102, 0.55, 76))},
    0.55: {"WM": (539.0, 64.0), "GM": (660.0, 76.0)},
    1.5: {"WM": (884.0, 72.0), "GM": (1124.0, 95.0)},
    3.0: {"WM": (1084.0, 69.0), "GM": (1820.0, 99.0)},
}

#: Where each set of values comes from.
SOURCES = {
    0.05: "O'Reilly & Webb, Magn Reson Med 2022;87(2):884-895 (in vivo, 50 mT)",
    0.10: "power-law interpolation between 0.05 T and 0.55 T (assumption)",
    0.55: "Campbell-Washburn et al., ISMRM 2020, abstract 0868 (in vivo MRF, 0.55 T)",
    1.5: "Stanisz et al., Magn Reson Med 2005;54:507-512 (in vitro, 37 C)",
    3.0: "Stanisz et al., Magn Reson Med 2005;54:507-512 (in vitro, 37 C)",
}

#: CSF (T1, T2) in ms; approximately field independent, 50 mT values.
CSF = (3695.0, 1584.0)

#: Field strengths with tissue values, in tesla.
FIELDS = sorted(TISSUES)


def field_tissues(B0):
    """Return (T1, T2) tensors for [WM, GM] at field B0 (one of FIELDS)."""
    if B0 not in TISSUES:
        raise KeyError(f"No tissue values for B0={B0} T; available: {FIELDS}")
    t = TISSUES[B0]
    return (torch.tensor([t["WM"][0], t["GM"][0]], dtype=DT),
            torch.tensor([t["WM"][1], t["GM"][1]], dtype=DT))
