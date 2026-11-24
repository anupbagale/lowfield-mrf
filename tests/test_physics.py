"""Physics checks: the EPG simulator and the CRB against independent references."""
import numpy as np
import pytest
import torch

import lfmrf as lf

DT = torch.float64


def _train(N=100):
    return 10 + 50 * np.abs(np.sin(np.pi * np.arange(N) / 100))


@pytest.mark.parametrize("B0", [0.05, 3.0])
def test_epg_matches_isochromat_bloch(B0):
    """EPG with all states kept equals a 720-isochromat Bloch simulation to machine precision."""
    fa = _train(80)
    T1, T2 = lf.TISSUES[B0]["WM"]
    s_epg = lf.epg_fisp(torch.tensor(fa)[None], torch.tensor([[T1]]), torch.tensor([[T2]]), n_states=81)[0, 0].numpy()
    s_iso = lf.bloch_isochromats(fa, T1, T2)
    assert np.max(np.abs(s_epg - s_iso)) / np.max(np.abs(s_iso)) < 1e-12


def test_state_truncation_error_is_small():
    fa = torch.tensor(_train(300))[None]
    T1, T2 = lf.field_tissues(3.0)
    ref = lf.epg_fisp(fa, T1[None], T2[None], n_states=301)
    s = lf.epg_fisp(fa, T1[None], T2[None], n_states=60)
    assert (torch.abs(s - ref).max() / torch.abs(ref).max()) < 1e-6


def test_batching_is_consistent():
    """Simulating trains and tissues in one batch equals simulating them one by one."""
    fa = torch.stack([torch.tensor(_train(50)), torch.full((50,), 30.0, dtype=DT)])
    T1 = torch.tensor([[300.0, 900.0], [300.0, 900.0]]); T2 = torch.tensor([[80.0, 60.0], [80.0, 60.0]])
    batch = lf.epg_fisp(fa, T1, T2)
    for s in range(2):
        for q in range(2):
            single = lf.epg_fisp(fa[s:s + 1], T1[s:s + 1, q:q + 1], T2[s:s + 1, q:q + 1])
            assert torch.allclose(batch[s, q], single[0, 0], atol=1e-14)


def test_periodic_steady_state_matches_brute_force_repetition():
    fa = torch.tensor(_train(60))[None]
    T1, T2, trec = 275.0, 102.0, 300.0
    m = 1.0
    for _ in range(80):
        s, z = lf.epg_fisp(fa, torch.tensor([[T1]]), torch.tensor([[T2]]), mz0=m, return_mz=True)
        m = float(1 - (1 - z) * np.exp(-trec / T1))
    sp = lf.epg_periodic(fa, torch.tensor([[T1]]), torch.tensor([[T2]]), Trec=trec)
    assert torch.abs(s - sp).max() < 1e-12


def test_periodic_with_long_recovery_equals_single_shot():
    fa = torch.tensor(_train(60))[None]
    T1, T2 = lf.field_tissues(0.05)
    assert torch.allclose(lf.epg_periodic(fa, T1[None], T2[None], Trec=1e7), lf.epg_fisp(fa, T1[None], T2[None]), atol=1e-14)


def test_crb_finite_difference_matches_autograd():
    """The finite-difference CRB equals one computed from an autograd Jacobian."""
    fa = torch.tensor(_train(100))[None]
    T1, T2 = 275.0, 102.0
    N = fa.shape[1]

    def f(th):
        s = lf.epg_fisp(fa, th[0:1][None], th[1:2][None], M0=th[2])[0, 0]
        return torch.cat([s.real, s.imag])

    th = torch.tensor([T1, T2, 1.0], dtype=DT)
    J = torch.func.jacfwd(f)(th)
    J = torch.complex(J[:N], J[N:])
    s0 = J[:, 2]
    J = torch.stack([J[:, 0], J[:, 1], s0, 1j * s0], -1)      # add the M0-phase column
    F = torch.real(torch.conj(J).T @ J)
    var = torch.diagonal(torch.linalg.inv(F))
    ref = (torch.sqrt(var[0]) / T1, torch.sqrt(var[1]) / T2)
    r = lf.crb(fa, torch.tensor([T1]), torch.tensor([T2]))
    assert abs(r["T1"].item() / ref[0].item() - 1) < 1e-6
    assert abs(r["T2"].item() / ref[1].item() - 1) < 1e-6


def test_crb_scales_linearly_with_noise():
    fa = torch.tensor(_train(100))[None]
    T1, T2 = lf.field_tissues(0.05)
    a, b = lf.crb(fa, T1, T2, sigma=1.0), lf.crb(fa, T1, T2, sigma=0.02)
    assert torch.allclose(b["T1"], 0.02 * a["T1"]) and torch.allclose(b["T2"], 0.02 * a["T2"])


def test_unknown_b1_never_improves_precision():
    fa = torch.tensor(_train(100))[None]
    T1, T2 = lf.field_tissues(0.05)
    a, b = lf.crb(fa, T1, T2), lf.crb(fa, T1, T2, with_b1=True)
    assert torch.all(b["T1"] >= a["T1"] - 1e-12) and torch.all(b["T2"] >= a["T2"] - 1e-12)


def test_variable_tr_matches_isochromat_bloch():
    """Variable-TR trains: EPG still equals the brute-force Bloch simulation."""
    rng = np.random.default_rng(1)
    fa = _train(60)
    tr = rng.uniform(8.0, 15.0, 60)
    T1, T2 = lf.TISSUES[0.05]["GM"]
    s_epg = lf.epg_fisp(torch.tensor(fa)[None], torch.tensor([[T1]]), torch.tensor([[T2]]), TR=tr, n_states=61)[0, 0].numpy()
    s_iso = lf.bloch_isochromats(fa, T1, T2, TR=tr)
    assert np.max(np.abs(s_epg - s_iso)) / np.max(np.abs(s_iso)) < 1e-12


def test_constant_tr_vector_equals_scalar_tr():
    fa = torch.tensor(_train(50))[None]
    T1, T2 = lf.field_tissues(0.05)
    a = lf.epg_fisp(fa, T1[None], T2[None], TR=12.0)
    b = lf.epg_fisp(fa, T1[None], T2[None], TR=np.full(50, 12.0))
    assert torch.allclose(a, b, atol=1e-15)


def test_bad_tr_is_rejected():
    fa = torch.tensor(_train(10))[None]
    T1, T2 = lf.field_tissues(0.05)
    with pytest.raises(ValueError):
        lf.epg_fisp(fa, T1[None], T2[None], TR=np.full(9, 12.0))
    with pytest.raises(ValueError):
        lf.epg_fisp(fa, T1[None], T2[None], TR=2.0, TE=3.0)
