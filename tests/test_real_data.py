"""Tests for the raw-data path used on the OSI2 ONE data: ISMRMRD loading, Pulseq definitions, CPMG EPG fit."""
import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
pytest.importorskip("scipy")

from lfmrf import analysis as A
from lfmrf import get_hardware

XML = """<?xml version="1.0"?>
<ismrmrdHeader xmlns="http://www.ismrm.org/ISMRMRD">
 <experimentalConditions><H1resonanceFrequency_Hz>2063884</H1resonanceFrequency_Hz></experimentalConditions>
 <acquisitionSystemInformation><systemFieldStrength_T>0.0485</systemFieldStrength_T></acquisitionSystemInformation>
 <encoding>
  <encodedSpace><matrixSize><x>{nxe}</x><y>{ny}</y><z>{nz}</z></matrixSize></encodedSpace>
  <reconSpace><matrixSize><x>{nx}</x><y>{ny}</y><z>{nz}</z></matrixSize>
   <fieldOfView_mm><x>200</x><y>200</y><z>200</z></fieldOfView_mm></reconSpace>
 </encoding>
</ismrmrdHeader>"""

SEQ = """# Pulseq sequence file
[VERSION]
major 1
minor 4

[DEFINITIONS]
FOV 0.2 0.2 0.2
Name test
inversion_times 0.05 0.1 0.3
TE 0.013

[BLOCKS]
"""


def _write_ismrmrd(path, img, discard=2):
    """Write images (T, Nz, Ny, Nx_encoded) as one-coil Cartesian ISMRMRD raw data (one readout per line)."""
    T, nz, ny, nxe = img.shape
    k = np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(img, axes=(1, 2, 3)), axes=(1, 2, 3)), axes=(1, 2, 3))
    idx_t = np.dtype([("kspace_encode_step_1", "<u2"), ("kspace_encode_step_2", "<u2"), ("contrast", "<u2")])
    head_t = np.dtype([("number_of_samples", "<u2"), ("discard_pre", "<u2"), ("discard_post", "<u2"),
                       ("active_channels", "<u2"), ("idx", idx_t)])
    acq_t = np.dtype([("head", head_t), ("traj", h5py.vlen_dtype(np.float32)), ("data", h5py.vlen_dtype(np.float32))])
    rows = []
    rng = np.random.default_rng(0)
    order = [(t, z, y) for t in range(T) for z in range(nz) for y in range(ny)]
    for i in rng.permutation(len(order)):                         # acquisition order must not matter
        t, z, y = order[i]
        line = np.concatenate([np.zeros(discard), k[t, z, y], np.zeros(discard)]).astype(np.complex64)
        head = np.zeros((), head_t)
        head["number_of_samples"], head["discard_pre"], head["discard_post"] = line.size, discard, discard
        head["active_channels"] = 1
        head["idx"]["kspace_encode_step_1"], head["idx"]["kspace_encode_step_2"], head["idx"]["contrast"] = y, z, t
        rows.append((head, np.zeros(0, np.float32), line.view(np.float32)))
    arr = np.empty(len(rows), acq_t)
    for j, r in enumerate(rows):
        arr[j] = r
    with h5py.File(path, "w") as f:
        g = f.create_group("dataset")
        g.create_dataset("xml", data=[XML.format(nxe=nxe, nx=nxe // 2, ny=ny, nz=nz).encode()])
        g.create_dataset("data", data=arr)


def test_read_seq_definitions(tmp_path):
    p = tmp_path / "s.seq"
    p.write_text(SEQ)
    d = A.read_seq_definitions(p)
    assert d["FOV"] == [0.2, 0.2, 0.2] and d["Name"] == "test" and d["TE"] == 0.013
    assert d["inversion_times"] == [0.05, 0.1, 0.3]


def test_load_ismrmrd_ir_3d(tmp_path):
    T, nz, ny, nx = 3, 4, 8, 8
    rng = np.random.default_rng(1)
    obj = rng.normal(size=(T, nz, ny, nx)) + 1j * rng.normal(size=(T, nz, ny, nx))
    full = np.zeros((T, nz, ny, 2 * nx), complex)              # readout oversampled by 2
    full[..., nx // 2:nx // 2 + nx] = obj
    _write_ismrmrd(tmp_path / "raw.h5", full)
    (tmp_path / "s.seq").write_text(SEQ)
    scan = A.load_ismrmrd(tmp_path / "raw.h5", tmp_path / "s.seq")
    assert scan.kind == "ir_se" and scan.meta["TI_ms"] == [50.0, 100.0, 300.0]
    assert scan.images.shape == (T, nz, ny, nx)
    assert scan.meta["B0_T"] == 0.0485 and scan.meta["fov_m"] == 0.2
    # one coil: combination keeps the magnitude
    assert np.allclose(np.abs(scan.images), np.abs(obj), atol=1e-4)
    sl = scan.slice(2)
    assert sl.images.shape == (T, ny, nx) and sl.meta["slice_index"] == 2


def test_load_ismrmrd_mese_echo_times(tmp_path):
    img = np.ones((4, 2, 4, 8), complex)
    _write_ismrmrd(tmp_path / "raw.h5", img)
    seq = SEQ.replace("inversion_times 0.05 0.1 0.3\n", "")
    (tmp_path / "s.seq").write_text(seq)
    scan = A.load_ismrmrd(tmp_path / "raw.h5", tmp_path / "s.seq")
    assert scan.kind == "mese"
    assert np.allclose(scan.meta["TE_ms"], [13, 26, 39, 52])


def test_cpmg_signal_reduces_to_exponential():
    TE = 13.0 * np.arange(1, 15)
    s = A.cpmg_signal(np.array([80.0]), np.array([1.0]), 14, 13.0)
    assert np.allclose(np.ravel(s), np.exp(-TE / 80.0), rtol=1e-6)
    s2 = np.ravel(A.cpmg_signal(np.array([80.0]), np.array([0.8]), 14, 13.0))
    assert s2[1] > s2[0] * 0.9                                   # stimulated echoes: second echo not just decayed


def test_fit_t2_epg_recovers_t2_with_imperfect_refocusing():
    sig = np.ravel(A.cpmg_signal(np.array([90.0]), np.array([0.85]), 14, 13.0))
    T2, B1 = A.fit_t2_epg(sig, 13.0)
    assert T2 == pytest.approx(90.0, rel=0.02)
    assert B1 == pytest.approx(0.85, abs=0.02)                   # default grid assumes B1 <= 1
    # the plain exponential fit is biased by the stimulated echoes
    assert abs(A.fit_t2_mese(sig, 13.0 * np.arange(1, 15), skip_first=0) - 90.0) > abs(T2 - 90.0)


def test_osi2one_profile():
    hw = get_hardware("osi2one-48mT")
    assert hw.B0 == 0.0485 and hw.max_grad <= 8.0
    assert abs(hw.larmor_hz - 2.065e6) < 2e3
