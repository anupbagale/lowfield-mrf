"""How signal-to-noise ratio (SNR) changes with field strength, and what that means for scan time.

The CRB results elsewhere in lfmrf are computed at matched per-sample noise, which is the fair way
to compare sequence *designs* (the optimal design does not depend on SNR). Real scanners differ in
SNR, and this module converts design results into scan-time and voxel-size factors between fields.

Model. The signal scales with B0^2 (polarization x induction). Noise comes from the RF coil and
from the body, whose resistances add; coil resistance grows as B0^(1/2) (skin effect) and body
resistance as B0^2. Hence

    SNR(B0) ~ B0^2 / sqrt(Bc^(3/2) * B0^(1/2) + B0^2)

which tends to B0^(7/4) below the crossover field Bc (coil noise dominates) and to B0 above it
(body noise dominates). Bc depends on the coil and the body part; it is a parameter, not a constant.
A simple power law SNR ~ B0^p is also available. Relaxation and sequence effects are NOT included
here: they enter through the CRB efficiencies passed to scan_time_factor.
"""
import numpy as np


def relative_snr(B0, B_ref=3.0, model="noise", B_cross=0.5, exponent=1.5):
    """SNR at field B0 relative to the SNR at B_ref (same voxel, coil geometry and bandwidth).

    model "noise": coil + body noise with crossover field B_cross (T).
    model "power": SNR ~ B0**exponent.
    """
    B0 = np.asarray(B0, float)
    if model == "power":
        f = lambda b: np.power(b, exponent)
    elif model == "noise":
        f = lambda b: b ** 2 / np.sqrt(B_cross ** 1.5 * np.sqrt(b) + b ** 2)
    else:
        raise ValueError("model must be 'noise' or 'power'")
    return f(B0) / f(np.asarray(B_ref, float))


def local_exponent(B0, **kw):
    """d log SNR / d log B0 at B0: 7/4 deep in the coil-noise regime, 1 deep in the body-noise regime."""
    h = 1e-4
    return float((np.log(relative_snr(B0 * (1 + h), **kw)) - np.log(relative_snr(B0 * (1 - h), **kw))) / (2 * h))


def scan_time_factor(B0, eff_B0, eff_ref, B_ref=3.0, **kw):
    """Scan time needed at B0 relative to B_ref for the same voxel size and the same T1/T2 precision.

    eff_* are design efficiencies (variance x time at equal per-sample noise, e.g. from lfmrf.crb).
    Variance scales with noise^2, i.e. 1/SNR^2, so time ~ efficiency / SNR^2.
    """
    return (eff_B0 / eff_ref) / relative_snr(B0, B_ref=B_ref, **kw) ** 2


def voxel_edge_factor(time_factor):
    """Isotropic voxel edge needed for the same precision in the SAME scan time, relative to the reference.

    SNR is proportional to voxel volume, so variance ~ 1 / (V^2 t); equal variance and time need
    V ~ sqrt(time_factor), i.e. an edge ~ time_factor**(1/6).
    """
    return np.asarray(time_factor, float) ** (1.0 / 6.0)


def equivalent_field(B0, gain, **kw):
    """Field at which a matched-SNR scanner would gain the same as an efficiency gain ``gain`` at B0.

    An efficiency gain g (scan-time ratio) is worth an SNR factor sqrt(g); returns the field B1 > B0 with
    SNR(B1) / SNR(B0) = sqrt(g), found by bisection on a log scale.
    """
    target = np.sqrt(gain)
    lo, hi = np.log(B0), np.log(B0 * 1e4)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        r = relative_snr(np.exp(mid), B_ref=B0, **kw)
        lo, hi = (mid, hi) if r < target else (lo, mid)
    return float(np.exp(0.5 * (lo + hi)))
