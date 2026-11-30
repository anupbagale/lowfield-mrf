"""B1 (transmit-field) estimation: B1 dictionaries and local refinement."""
import numpy as np
import pytest
import torch

import lfmrf as lf

DT = torch.float64


def _train(N=80):
    return torch.tensor(10 + 50 * np.abs(np.sin(np.pi * np.arange(N) / 100)), dtype=DT)


def test_b1_dictionary_recovers_t1_t2_and_b1():
    f = _train()
    D, T1v, T2v, B1v = lf.b1_dictionary(f, b1_range=(0.8, 1.2), b1_step=0.05, T1_range=(200, 450), T2_range=(60, 160), step=0.05)
    assert len(np.unique(B1v.numpy())) == 9
    i = len(T1v) // 3
    sig = lf.epg_fisp(f[None], T1v[i].view(1, 1), T2v[i].view(1, 1), b1=B1v[i].view(1, 1))[0]
    t1, t2, b1 = lf.match(sig, D, T1v, T2v, B1v)
    assert (float(t1), float(t2), float(b1)) == pytest.approx((float(T1v[i]), float(T2v[i]), float(B1v[i])))


def test_refine_recovers_truth_in_2d_and_3d():
    f = _train()
    sig = lf.epg_fisp(f[None], torch.tensor([[275.0]]), torch.tensor([[102.0]]), b1=torch.tensor([[0.9]]))[0, 0]
    t1, t2, b1 = lf.refine(sig, f, 330.0, 80.0, B1=1.05)
    assert (t1, t2, b1) == pytest.approx((275.0, 102.0, 0.9), rel=2e-3)
    sig1 = lf.epg_fisp(f[None], torch.tensor([[275.0]]), torch.tensor([[102.0]]))[0, 0]
    assert lf.refine(sig1, f, 240.0, 130.0) == pytest.approx((275.0, 102.0), rel=2e-3)


def test_refine_with_slice_profile():
    f = _train(60)
    P = lf.sinc_slice_profile(n_pos=16)
    sig = lf.apply_profile(lf.epg_fisp, P, f[None], torch.tensor([[275.0]]), torch.tensor([[102.0]]))[0, 0]
    assert lf.refine(sig, f, 250.0, 120.0, profile=P) == pytest.approx((275.0, 102.0), rel=2e-3)


def test_crb_reports_b1_precision():
    T1, T2 = lf.field_tissues(0.05)
    r = lf.crb(_train()[None], T1, T2, with_b1=True)
    assert "B1" in r and torch.all(r["B1"] > 0)
