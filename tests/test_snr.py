"""SNR-vs-field model: limits, normalization and conversions."""
import numpy as np
import pytest

import lfmrf as lf


def test_reference_field_has_unit_snr():
    assert lf.relative_snr(3.0) == pytest.approx(1.0)
    assert lf.relative_snr(0.05, B_ref=0.05, model="power") == pytest.approx(1.0)


def test_noise_model_limits():
    """7/4 power law far below the crossover field, linear far above it."""
    assert lf.local_exponent(1e-4, B_cross=0.5) == pytest.approx(1.75, abs=0.01)
    assert lf.local_exponent(1e3, B_cross=0.5) == pytest.approx(1.0, abs=0.01)
    e = [lf.local_exponent(b, B_cross=0.5) for b in (0.01, 0.1, 0.5, 3.0)]
    assert all(a > b for a, b in zip(e, e[1:]))          # exponent falls smoothly through the crossover


def test_power_model_is_exact():
    assert lf.relative_snr(0.05, model="power", exponent=1.5) == pytest.approx((0.05 / 3.0) ** 1.5)


def test_snr_increases_with_field():
    b = np.geomspace(0.01, 7, 50)
    assert np.all(np.diff(lf.relative_snr(b)) > 0)


def test_scan_time_and_voxel_conversions():
    # same design efficiency: time factor is 1/SNR^2
    t = lf.scan_time_factor(0.05, 1.0, 1.0, model="power", exponent=1.0)
    assert t == pytest.approx(60.0 ** 2)
    assert lf.voxel_edge_factor(64.0) == pytest.approx(2.0)


def test_equivalent_field_inverts_snr_gain():
    b1 = lf.equivalent_field(0.05, 4.0, model="power", exponent=1.0)
    assert b1 == pytest.approx(0.1, rel=1e-6)            # 4x time gain = 2x SNR = doubling B0 when SNR ~ B0
