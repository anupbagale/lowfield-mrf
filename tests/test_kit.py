"""Tests for the phantom scan kit: hardware profiles, sequences, segmented model, analysis round trip."""
import json

import numpy as np
import pytest
import torch

torch.set_default_dtype(torch.float64)
pytest.importorskip("pypulseq")
pytest.importorskip("scipy")

from lfmrf import epg_fisp, epg_periodic, epg_segmented, get_hardware
from lfmrf import analysis as A
from lfmrf.pulseq import build_mrf_seq
from lfmrf.refseq import build_ir_se_seq, build_mese_seq

FLIPS = np.linspace(10, 70, 24)


def test_hardware_profiles():
    hw = get_hardware("halbach-50mT", max_grad=8.0)
    assert hw.max_grad == 8.0 and hw.B0 == 0.05
    assert abs(hw.larmor_hz - 2.1289e6) < 1e3
    with pytest.raises(ValueError):
        get_hardware("no-such-scanner")


@pytest.mark.parametrize("excitation", ["block", "sinc"])
def test_mrf_seq_labels_and_timing(excitation):
    seq, info = build_mrf_seq(FLIPS, Nx=16, Ny=16, n_lines=4, Trec=0.2, excitation=excitation, dummies=1)
    ok, _ = seq.check_timing()
    assert ok
    lab = info["labels"]
    assert lab["line"].size == 4 * len(FLIPS)
    assert list(lab["frame"][:3]) == [0, 1, 2]
    m = info["meta"]
    assert m["excitation"] == excitation and m["Trec_ms"] > 200
    assert np.allclose(m["flips_deg"], FLIPS)


def test_block_excitation_shortens_te():
    _, sinc = build_mrf_seq(FLIPS[:2], n_lines=1, TR=1.0)
    _, block = build_mrf_seq(FLIPS[:2], n_lines=1, TR=1.0, excitation="block")
    assert block["TE_min"] < sinc["TE_min"]


def test_reference_sequences():
    seq, info = build_ir_se_seq(TIs=(0.05, 0.3), Trec=0.3, Nx=16, Ny=8)
    assert seq.check_timing()[0]
    assert info["labels"]["line"].size == 2 * 8
    assert info["meta"]["TE_ms"] >= info["TE_min"] * 1e3 - 1e-6
    seq, info = build_mese_seq(n_echoes=6, TR=0.3, Nx=16, Ny=8)
    assert seq.check_timing()[0]
    assert info["labels"]["contrast"].max() == 5
    assert np.allclose(np.diff(info["meta"]["TE_ms"]), info["meta"]["ESP_ms"])
    for hw in ("default", "halbach-50mT"):
        assert build_mese_seq(n_echoes=4, ESP=10e-3, TR=0.2, Nx=16, Ny=4, hardware=hw)[0].check_timing()[0]


def test_segmented_model():
    f = torch.tensor(FLIPS)[None]
    T1, T2 = torch.tensor([[300.0, 1200.0]]), torch.tensor([[100.0, 400.0]])
    kw = dict(Trec=600.0, TR=10.0, TE=3.0)
    p = epg_periodic(f, T1, T2, **kw)
    assert torch.allclose(epg_segmented(f, T1, T2, segments=0, **kw), p)
    s_auto, s40 = epg_segmented(f, T1, T2, **kw), epg_segmented(f, T1, T2, segments=40, **kw)
    assert torch.linalg.norm(s_auto - s40) / torch.linalg.norm(s40) < 1e-4
    diff = (torch.linalg.norm(s40 - p, dim=-1) / torch.linalg.norm(p, dim=-1))[0]
    assert diff[1] > diff[0]                   # carry-over matters more for the long-T1 tissue


def test_b1_inversion():
    f = torch.tensor(FLIPS)[None]
    T1, T2 = torch.tensor([[400.0]]), torch.tensor([[80.0]])
    ideal = epg_fisp(f, T1, T2)
    assert torch.allclose(epg_fisp(f, T1, T2, inversion="b1"), ideal)
    b1 = torch.tensor([[0.9]])
    weak = epg_fisp(f, T1, T2, b1=b1, inversion="b1")
    assert not torch.allclose(weak, epg_fisp(f, T1, T2, b1=b1))


def _tube_images(meta, signals, n_tubes):
    """Images (T, Ny, Nx) with n_tubes discs on a ring, tube j carrying signals[:, j]."""
    Ny, Nx = meta["Ny"], meta["Nx"]
    fov = meta["fov_m"] * 1e3
    y = (np.arange(Ny) - Ny // 2) * fov / Ny
    x = (np.arange(Nx) - Nx // 2) * fov / Nx
    Y, X = np.meshgrid(y, x, indexing="ij")
    img = np.zeros((signals.shape[0], Ny, Nx), complex)
    for j in range(n_tubes):
        a = 2 * np.pi * j / n_tubes
        disc = (X - 55 * np.cos(a)) ** 2 + (Y - 55 * np.sin(a)) ** 2 <= 14 ** 2
        img[:, disc] += signals[:, j:j + 1]
    return img


def _raw_from_images(img, meta, osf=1):
    k = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(img, axes=(-2, -1))), axes=(-2, -1))
    if osf > 1:                                 # simulate readout oversampling by zero-padding image space
        pad = (osf - 1) * img.shape[-1] // 2
        im2 = np.pad(img, ((0, 0), (0, 0), (pad, pad)))
        k = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(im2, axes=(-2, -1))), axes=(-2, -1))
    lab = meta["labels"]
    c = lab["frame"] if "frame" in lab else lab["contrast"]
    return k[c, lab["line"], :]


def test_analysis_round_trip(tmp_path):
    truth = [(200.0, 60.0), (500.0, 150.0), (900.0, 300.0)]
    # IR
    _, info = build_ir_se_seq(TIs=(0.05, 0.15, 0.4, 1.0, 2.0), Trec=1.0, Nx=32, Ny=32)
    meta = dict(info["meta"], labels=info["labels"])
    TI = np.array(meta["TI_ms"])
    sig = np.stack([1 - 1.9 * np.exp(-TI / t1) for t1, _ in truth], 1) * np.exp(0.7j)
    for osf in (1, 2):
        ir = A.reconstruct(_raw_from_images(_tube_images(meta, sig, 3), meta, osf), meta)
        ir.tubes = A.find_tubes(ir)
        assert len(ir.tubes) == 3
        got = sorted(A.fit_t1_ir(A.roi_signal(ir, t["mask"]), TI) for t in ir.tubes)
        assert np.allclose(got, [t[0] for t in truth], rtol=2e-3)
    # MESE
    _, info = build_mese_seq(n_echoes=16, ESP=10e-3, TR=1.0, Nx=32, Ny=32)
    meta = dict(info["meta"], labels=info["labels"])
    TE = np.array(meta["TE_ms"])
    sig = np.stack([np.exp(-TE / t2) for _, t2 in truth], 1)
    me = A.reconstruct(_raw_from_images(_tube_images(meta, sig, 3), meta), meta)
    me.tubes = A.find_tubes(me)
    got = sorted(A.fit_t2_mese(A.roi_signal(me, t["mask"]), TE) for t in me.tubes)
    assert np.allclose(got, [t[1] for t in truth], rtol=2e-3)
    # MRF, through the JSON file the kit would write
    _, info = build_mrf_seq(FLIPS, Nx=32, Ny=32, Trec=0.5, excitation="block", dummies=1)
    meta = dict(info["meta"], labels={k: v.tolist() for k, v in info["labels"].items()})
    path = tmp_path / "mrf.json"
    path.write_text(json.dumps(meta))
    meta = A.load_meta(path)
    kw, _ = A.mrf_model(meta)
    T1 = torch.tensor([[t[0] for t in truth]])
    T2 = torch.tensor([[t[1] for t in truth]])
    b1 = torch.full_like(T1, 0.93)
    sig = epg_segmented(torch.tensor(FLIPS)[None], T1, T2, b1=b1, **kw)[0].T.numpy()
    np.save(tmp_path / "raw.npy", _raw_from_images(_tube_images(meta, sig, 3), meta))
    mrf = A.load_scan(path, tmp_path / "raw.npy")
    D = A.mrf_dictionary(meta, T1_range=(150, 1200), T2_range=(40, 400), step=0.05, b1_range=(0.85, 1.05))
    for t in mrf.tubes:
        est = A.fit_mrf_roi(mrf, t["mask"], dictionary=D)
        j = int(np.argmin([abs(est["T1"] - tr[0]) for tr in truth]))
        assert abs(est["T1"] / truth[j][0] - 1) < 0.01 and abs(est["T2"] / truth[j][1] - 1) < 0.01
        assert abs(est["B1"] - 0.93) < 0.01


def test_make_kit(tmp_path):
    from lfmrf.kit import make_kit
    s = make_kit(tmp_path / "kit", hardware="halbach-50mT", flips=FLIPS, mrf_matrix=16, ref_matrix=16,
                 TIs=(0.05, 0.2), n_echoes=4)
    assert set(s["sequences"]) == {"mrf_block", "mrf_sinc", "ir_se", "mese"}
    assert s["sequences"]["mrf_sinc"]["notes"]           # weak gradients: sinc pulse/TR adjusted
    meta = A.load_meta(tmp_path / "kit" / "mese.json")
    assert meta["n_adc"] == 4 * 16 and meta["timing_ok"]
    assert (tmp_path / "kit" / "SCAN_PROTOCOL.md").exists()


def test_mrzero_agrees_with_epg(tmp_path):
    pytest.importorskip("MRzeroCore")
    from lfmrf.simulate import tube_phantom, simulate_mrzero
    seq, info = build_mrf_seq(FLIPS, Nx=24, Ny=24, Trec=0.5, excitation="block", dummies=2)
    seq.write(str(tmp_path / "t.seq"))
    meta = dict(info["meta"], labels=info["labels"])
    ph = tube_phantom(n=48, tubes=((300.0, 100.0),), ring_radius_mm=0.0, tube_diameter_mm=40.0)
    raw = simulate_mrzero(tmp_path / "t.seq", ph, 24)
    scan = A.reconstruct(raw, meta)
    scan.tubes = A.find_tubes(scan)
    s = A.roi_signal(scan, scan.tubes[0]["mask"])
    kw, _ = A.mrf_model(meta)
    e = epg_segmented(torch.tensor(FLIPS)[None], torch.tensor([[300.0]]), torch.tensor([[100.0]]), **kw)[0, 0].numpy()
    c = np.vdot(e, s) / np.vdot(e, e)
    assert np.linalg.norm(s / c - e) / np.linalg.norm(e) < 0.02


def test_optimize_periodic_fixed_recovery():
    from lfmrf import optimize_periodic
    f, trec, info = optimize_periodic(0.05, 30, n_starts=1, iters=3, trec_fixed=400.0, segments="auto")
    assert abs(trec - 400.0) < 1e-9 and f.shape == (30,)
    assert float(f.max()) <= 90.0 + 1e-9
