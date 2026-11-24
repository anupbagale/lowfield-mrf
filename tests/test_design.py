"""Optimization, dictionary matching, phantom, Pulseq export and CLI."""
import json

import numpy as np
import pytest
import torch

import lfmrf as lf


def test_optimizer_improves_on_constant_train():
    T1, T2 = lf.field_tissues(0.05)
    flips, info = lf.optimize(B0=0.05, N=60, n_starts=2, iters=60, seed=0)
    assert flips.shape == (60,) and float(flips.min()) >= 0 and float(flips.max()) <= 90
    c_opt = float(lf.cost(flips[None], T1, T2))
    c_const = float(lf.cost(torch.full((1, 60), 30.0, dtype=torch.float64), T1, T2))
    assert c_opt < 0.5 * c_const


def test_rms_cap_is_respected():
    f = lf.flips_from_ctrl(torch.full((1, 8), 3.0, dtype=torch.float64), 50, amax=90, rms_max=40)
    assert float(torch.sqrt((f ** 2).mean())) <= 40 + 1e-9


def test_periodic_optimizer_returns_positive_recovery():
    flips, trec, info = lf.optimize_periodic(B0=0.05, N=40, n_starts=1, iters=10)
    assert flips.shape == (40,) and trec > 0


def test_noise_free_dictionary_match_recovers_truth():
    fa = lf.sinusoidal_schedule(100)[0]
    D, T1v, T2v, _ = lf.make_dictionary(fa, (150, 600), (40, 250), step=0.02)
    i = len(T1v) // 3
    sig = lf.epg_fisp(fa[None], T1v[i].view(1, 1), T2v[i].view(1, 1))[0]
    t1, t2 = lf.match(3.7 * sig, D, T1v, T2v)        # arbitrary M0 scale
    assert float(t1) == pytest.approx(float(T1v[i])) and float(t2) == pytest.approx(float(T2v[i]))


def test_phantom_maps_are_close_to_truth():
    lab = lf.brain_phantom(48)
    T1t, T2t, _ = lf.phantom_maps(lab)
    fa = lf.sinusoidal_schedule(100)[0]
    T1e, T2e = lf.simulate_and_match(fa, lab, sigma=0.002, T1_range=(100, 5000), T2_range=(20, 2500), step=0.03)
    wm = lab == 3
    assert abs(np.nanmedian(T1e[wm]) / T1t[wm][0] - 1) < 0.05
    assert abs(np.nanmedian(T2e[wm]) / T2t[wm][0] - 1) < 0.05


def test_pulseq_export_passes_timing_check(tmp_path):
    pytest.importorskip("pypulseq")
    from lfmrf.pulseq import build_mrf_seq
    seq, t = build_mrf_seq(np.linspace(5, 80, 20), n_lines=2, Trec=0.2)
    ok, _ = seq.check_timing()
    assert ok and t["TR_min"] < 10e-3
    seq.write(str(tmp_path / "x.seq"))
    assert (tmp_path / "x.seq").stat().st_size > 0


def test_cli_design(tmp_path):
    from lfmrf.cli import main
    out = tmp_path / "d"
    main(["design", "--field", "0.05", "--n", "30", "--iters", "5", "--starts", "1", "--out", str(out)])
    meta = json.loads((tmp_path / "d.json").read_text())
    assert meta["N"] == 30 and len(np.loadtxt(tmp_path / "d_flips.txt")) == 30


def test_jiang2015_pattern_matches_publication():
    flips, tr = lf.jiang2015_pattern()
    assert flips.shape == (1, 1000) and tr.shape == (1000,)
    assert float(flips.min()) == pytest.approx(0.0) and float(flips.max()) == pytest.approx(70.0)
    assert 11.6 < float(tr.min()) and float(tr.max()) < 14.4
    assert float(tr.sum()) / 1000 == pytest.approx(13.13, abs=0.01)     # total train duration, s
    f100, tr100 = lf.jiang2015_pattern(100)
    assert f100.shape == (1, 100) and torch.equal(f100[0], flips[0, :100])


def test_crb_accepts_variable_tr():
    flips, tr = lf.jiang2015_pattern(200)
    T1, T2 = lf.field_tissues(0.05)
    r = lf.crb(flips, T1, T2, TR=tr)
    assert torch.all(torch.isfinite(r["T1"])) and torch.all(r["T2"] > 0)
