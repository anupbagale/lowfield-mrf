"""Slice-profile checks: excitation physics, integration, and use in the CRB and dictionaries."""
import numpy as np
import pytest
import torch

import lfmrf as lf

DT = torch.float64


@pytest.fixture(scope="module")
def profile():
    return lf.sinc_slice_profile()


def _train(N=60):
    return torch.tensor(10 + 50 * np.abs(np.sin(np.pi * np.arange(N) / 100)), dtype=DT)[None]


def test_centre_gets_nominal_flip(profile):
    for a in (10, 45, 90, 150):
        assert profile.flip_at_centre(a) == pytest.approx(a, rel=1e-3)


def test_small_tip_width_equals_slice_thickness(profile):
    eff = profile.ratio[np.argmin(abs(profile.alpha_grid - 5.0))]
    half_width = np.interp(0.5, eff[::-1], profile.z[::-1])
    assert 2 * half_width == pytest.approx(profile.thickness, rel=0.03)


def test_waveform_matches_pypulseq():
    pp = pytest.importorskip("pypulseq")
    tt, sig, bw = lf.sliceprofile.sinc_waveform(dwell=1e-6)
    sysopts = pp.Opts(rf_raster_time=1e-6)
    rf = pp.make_sinc_pulse(flip_angle=1.0, duration=1.6e-3, apodization=0.5, time_bw_product=4,
                            system=sysopts, use="excitation")
    assert np.allclose(np.real(rf.signal), sig, rtol=1e-6, atol=1e-6 * np.max(sig))


def test_flat_profile_equals_ideal_signal():
    T1, T2 = lf.field_tissues(0.05)
    ideal = lf.epg_fisp(_train(), T1[None], T2[None])
    flat = lf.apply_profile(lf.epg_fisp, lf.flat_profile(), _train(), T1[None], T2[None])
    assert torch.allclose(ideal, flat, atol=1e-14)


def test_slice_integration_converges():
    T1, T2 = lf.field_tissues(0.05)
    a = lf.apply_profile(lf.epg_fisp, lf.sinc_slice_profile(), _train(), T1[None], T2[None])           # default 40 positions
    b = lf.apply_profile(lf.epg_fisp, lf.sinc_slice_profile(n_pos=128), _train(), T1[None], T2[None])
    assert (torch.abs(a - b).max() / torch.abs(b).max()) < 1e-3


def test_profile_dictionary_recovers_truth(profile):
    f = _train(80)[0]
    D, T1v, T2v, _ = lf.make_dictionary(f, (200, 450), (60, 160), step=0.03, profile=profile)
    i = len(T1v) // 2
    sig = lf.apply_profile(lf.epg_fisp, profile, f[None], T1v[i].view(1, 1), T2v[i].view(1, 1))[0]
    t1, t2 = lf.match(sig, D, T1v, T2v)
    assert float(t1) == pytest.approx(float(T1v[i])) and float(t2) == pytest.approx(float(T2v[i]))


def test_crb_with_profile_is_differentiable(profile):
    T1, T2 = lf.field_tissues(0.05)
    f = _train(40).clone().requires_grad_(True)
    r = lf.crb(f, T1, T2, profile=profile)
    (r["T1"].sum() + r["T2"].sum()).backward()
    assert torch.all(torch.isfinite(f.grad)) and float(f.grad.abs().sum()) > 0
