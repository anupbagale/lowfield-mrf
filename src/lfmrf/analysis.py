"""Analyse a phantom scan made with the scan kit: images, tube regions, reference fits, MRF maps.

The raw data of one scan is a complex array of shape (n_adc, n_samples), or (n_coils, n_adc, n_samples),
with the ADC events in the order the sequence plays them. The kit's JSON file for that sequence
(written by ``lfmrf.kit.make_kit``) says which k-space line and which contrast (TI, echo or MRF time
frame) every ADC event belongs to, so no scanner-specific ordering is needed. If the scanner
oversamples the readout (n_samples a multiple of Nx), the extra field of view is cropped.

Typical use::

    from lfmrf import analysis as A
    ir   = A.load_scan("kit/ir_se.json",   "ir_raw.npy")
    mese = A.load_scan("kit/mese.json",    "mese_raw.npy")
    mrf  = A.load_scan("kit/mrf_block.json", "mrf_raw.npy")
    table = A.compare(ir, mese, mrf)
"""
import json
from dataclasses import dataclass, field

import numpy as np
import torch



# ----------------------------------------------------------------------------------------- loading
def load_meta(path):
    """Read a kit JSON file (sequence parameters + ADC labels)."""
    with open(path) as fh:
        meta = json.load(fh)
    meta["labels"] = {k: np.asarray(v) for k, v in meta["labels"].items()}
    return meta


def load_raw(path, key=None):
    """Load raw samples from .npy, .npz or .mat. key selects the array in .npz/.mat files
    (default: 'data', 'raw' or the largest complex array)."""
    path = str(path)
    if path.endswith(".npy"):
        return np.load(path)
    if path.endswith(".npz"):
        arrs = dict(np.load(path))
    elif path.endswith(".mat"):
        from scipy.io import loadmat
        arrs = {k: v for k, v in loadmat(path).items() if not k.startswith("__")}
    else:
        raise ValueError("raw data must be .npy, .npz or .mat")
    if key is not None:
        return arrs[key]
    for k in ("data", "raw", "kspace"):
        if k in arrs:
            return arrs[k]
    cands = [v for v in arrs.values() if isinstance(v, np.ndarray) and np.iscomplexobj(v)]
    if not cands:
        raise ValueError(f"no complex array found in {path}; pass key=")
    return max(cands, key=np.size)


# ------------------------------------------------------------------------------------- reconstruction
def _ifft2c(k):
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k, axes=(-2, -1)), axes=(-2, -1)), axes=(-2, -1))


def sort_kspace(raw, meta):
    """Arrange raw ADC data into k-space (n_coils, n_contrasts, Ny, Nx).

    The contrast axis is the TI (IR), the echo (MESE) or the time frame (MRF).
    """
    raw = np.asarray(raw)
    if raw.ndim == 2:
        raw = raw[None]
    lab = meta["labels"]
    line = lab["line"]
    contrast = lab["frame"] if "frame" in lab else lab["contrast"]
    n_coils, n_adc, n_s = raw.shape
    if n_adc != line.size:
        raise ValueError(f"the data has {n_adc} ADC events but the sequence has {line.size}")
    Nx, Ny = meta["Nx"], meta["Ny"]
    if n_s % Nx:
        raise ValueError(f"{n_s} samples per readout is not a multiple of Nx = {Nx}")
    k = np.zeros((n_coils, int(contrast.max()) + 1, Ny, n_s), complex)
    k[:, contrast, line, :] = raw
    if n_s != Nx:            # readout oversampling (larger FOV along x): crop the extra FOV in image space
        x = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(k, axes=-1), axis=-1), axes=-1)
        x = x[..., (n_s - Nx) // 2:(n_s + Nx) // 2]
        k = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(x, axes=-1), axis=-1), axes=-1)
    return k


def combine_coils(img, ref_index=None):
    """Combine coil images (C, T, Ny, Nx) into (T, Ny, Nx), keeping the signal phase consistent over T.

    Weights come from one reference contrast (default: the one with the most energy): w_c = conj(I_c)/rss.
    """
    if img.shape[0] == 1:
        return img[0]
    if ref_index is None:
        ref_index = int(np.argmax(np.sum(np.abs(img) ** 2, axis=(0, 2, 3))))
    ref = img[:, ref_index]
    w = np.conj(ref) / np.maximum(np.sqrt(np.sum(np.abs(ref) ** 2, axis=0)), 1e-30)
    return np.einsum("cyx,ctyx->tyx", w, img)


@dataclass
class Scan:
    """One reconstructed scan: complex images (T, Ny, Nx) and the sequence parameters."""
    images: np.ndarray
    meta: dict
    tubes: list = field(default_factory=list)

    @property
    def kind(self):
        return self.meta["kind"]

    def coords_mm(self):
        """(y, x) pixel-centre coordinates in mm, with 0 at the centre of k-space's image."""
        Ny, Nx = self.images.shape[-2:]
        fov = self.meta["fov_m"] * 1e3
        return (np.arange(Ny) - Ny // 2) * fov / Ny, (np.arange(Nx) - Nx // 2) * fov / Nx


def reconstruct(raw, meta):
    """Sorted, Fourier-transformed and coil-combined images as a Scan."""
    k = sort_kspace(raw, meta)
    img = _ifft2c(k)
    ref = len(meta["TI_ms"]) - 1 if meta["kind"] == "ir_se" else None       # IR: weights from the longest TI
    return Scan(combine_coils(img, ref), meta)


def load_scan(meta_path, raw_path, key=None):
    """load_meta + load_raw + reconstruct + find_tubes."""
    meta = load_meta(meta_path)
    scan = reconstruct(load_raw(raw_path, key), meta)
    scan.tubes = find_tubes(scan)
    return scan


# ------------------------------------------------------------------------------------------- tubes
def magnitude_image(scan):
    """The image used to find tubes: root-sum-of-squares over contrasts."""
    return np.sqrt(np.sum(np.abs(scan.images) ** 2, axis=0))


def find_tubes(scan, threshold=0.3, min_diameter_mm=6.0, erode_px=1):
    """Find the tubes as connected bright regions; returns a list of dicts sorted by angle.

    Each dict has "mask" (bool image), "centre_mm" (y, x) and "area_mm2". Regions smaller than a disc of
    min_diameter_mm are dropped; erode_px pixels are removed at the edge to avoid partial volume.
    """
    from scipy import ndimage
    mag = magnitude_image(scan)
    level = threshold * np.percentile(mag, 99.5)
    lab, n = ndimage.label(mag > level)
    y, x = scan.coords_mm()
    px = (y[1] - y[0]) * (x[1] - x[0])
    tubes = []
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() * px < np.pi * (min_diameter_mm / 2) ** 2:
            continue
        core = ndimage.binary_erosion(m, iterations=erode_px) if erode_px else m
        if core.sum() < 3:
            core = m
        iy, ix = np.nonzero(core)
        tubes.append({"mask": core, "centre_mm": (float(y[iy].mean()), float(x[ix].mean())),
                      "area_mm2": float(m.sum() * px)})
    tubes.sort(key=lambda t: (np.arctan2(t["centre_mm"][0], t["centre_mm"][1]), np.hypot(*t["centre_mm"])))
    return tubes


def pair_tubes(tubes_a, tubes_b, max_dist_mm=10.0):
    """Pair tubes found in two scans by their centres; returns a list of (i_a, i_b)."""
    pairs = []
    for i, a in enumerate(tubes_a):
        d = [np.hypot(a["centre_mm"][0] - b["centre_mm"][0], a["centre_mm"][1] - b["centre_mm"][1]) for b in tubes_b]
        if d and min(d) <= max_dist_mm:
            pairs.append((i, int(np.argmin(d))))
    return pairs


def roi_signal(scan, mask):
    """Mean complex signal over a mask, for every contrast (T,)."""
    return scan.images[:, mask].mean(axis=1)


# ------------------------------------------------------------------------------- reference fits
def _phase_to_real(sig, ref_index=-1):
    """Rotate complex signals (T, P) so the reference contrast is real and positive; return the real part."""
    ph = np.exp(-1j * np.angle(sig[ref_index]))
    return np.real(sig * ph)


def fit_t1_ir(signal, TI_ms, T1_grid=None):
    """Fit S(TI) = A + B exp(-TI/T1) to phase-corrected IR signals (T,) or (T, P).

    A grid search over T1 with the linear parameters solved exactly, then a local refinement. Works for
    any inversion efficiency (B/A) and recovery delay. Returns T1 (ms) with shape (P,) or scalar.
    """
    TI = np.asarray(TI_ms, float)
    s = np.asarray(signal)
    scalar = s.ndim == 1
    s = s.reshape(len(TI), -1)
    if np.iscomplexobj(s):
        s = _phase_to_real(s)
    if T1_grid is None:
        T1_grid = np.exp(np.linspace(np.log(10), np.log(10000), 1200))

    def resid(t1s, ss):
        E = np.exp(-TI[None, :] / t1s[:, None])                     # (G, T)
        X = np.stack([np.ones_like(E), E], -1)                      # (G, T, 2)
        coef = np.linalg.pinv(X) @ ss                               # (G, 2, P)
        return np.sum((X @ coef - ss[None]) ** 2, axis=1)           # (G, P)

    best = T1_grid[np.argmin(resid(T1_grid, s), axis=0)]
    out = np.empty_like(best)
    for j, b in enumerate(best):                                    # refine around each estimate
        g = b * np.exp(np.linspace(-0.02, 0.02, 201))
        out[j] = g[np.argmin(resid(g, s[:, j:j + 1])[:, 0])]
    best = out
    return float(best[0]) if scalar else best


def fit_t2_mese(signal, TE_ms, skip_first=1, T2_grid=None):
    """Fit S(TE) = A exp(-TE/T2) to the magnitude of multi-echo signals (T,) or (T, P).

    The first echo is skipped by default: with imperfect refocusing pulses it lacks the stimulated-echo
    contribution that later echoes carry. Returns T2 (ms).
    """
    TE = np.asarray(TE_ms, float)[skip_first:]
    s = np.abs(np.asarray(signal)).reshape(len(TE_ms), -1)[skip_first:]
    scalar = np.ndim(signal) == 1
    if T2_grid is None:
        T2_grid = np.exp(np.linspace(np.log(2), np.log(5000), 1200))

    def resid(t2s, ss):
        E = np.exp(-TE[None, :] / t2s[:, None])                     # (G, T)
        coef = (E @ ss) / np.sum(E ** 2, axis=1, keepdims=True)     # (G, P)
        return np.sum((E[:, :, None] * coef[:, None, :] - ss[None]) ** 2, axis=1)

    best = T2_grid[np.argmin(resid(T2_grid, s), axis=0)]
    out = np.empty_like(best)
    for j, b in enumerate(best):
        g = b * np.exp(np.linspace(-0.02, 0.02, 201))
        out[j] = g[np.argmin(resid(g, s[:, j:j + 1])[:, 0])]
    return float(out[0]) if scalar else out


# ------------------------------------------------------------------------------------------ MRF fit
def mrf_model(meta):
    """Simulation keywords and slice profile matching an MRF kit sequence."""
    kw = {"TR": meta["TR_ms"], "TE": meta["TE_ms"], "TI": meta["TI_ms"], "Trec": meta["Trec_ms"],
          "inversion": "b1"}                       # the kit's inversion is a block pulse: it sees B1 too
    profile = None
    if meta["excitation"] == "sinc":
        from .sliceprofile import sinc_slice_profile
        profile = sinc_slice_profile(duration=meta["rf_dur_s"], thickness=meta["slice_thickness_m"])
    return kw, profile


def mrf_dictionary(meta, with_b1=True, T1_range=(30, 4000), T2_range=(8, 2000), step=0.04,
                   b1_range=(0.7, 1.3), b1_step=0.04):
    """Dictionary for an MRF kit sequence (periodic steady state, slice profile for sinc pulses)."""
    from .dictionary import make_dictionary
    kw, profile = mrf_model(meta)
    b1v = np.round(np.arange(b1_range[0], b1_range[1] + b1_step / 2, b1_step), 10) if with_b1 else (1.0,)
    return make_dictionary(meta["flips_deg"], T1_range, T2_range, step=step, b1_values=b1v, profile=profile,
                           dtype=torch.complex64, **kw)


def fit_mrf(scan, mask=None, dictionary=None, with_b1=True):
    """Match every pixel (inside mask, default: all tubes) to the dictionary.

    Returns maps dict with "T1", "T2", "B1" (NaN outside the mask) and "PD" (complex scale).
    """
    if mask is None:
        mask = np.zeros(scan.images.shape[1:], bool)
        for t in scan.tubes:
            mask |= t["mask"]
    D, T1v, T2v, B1v = mrf_dictionary(scan.meta, with_b1) if dictionary is None else dictionary
    sig = torch.as_tensor(scan.images[:, mask].T.copy())
    t1, t2, b1, idx = _match_with_index(sig, D, T1v, T2v, B1v)
    maps = {k: np.full(mask.shape, np.nan) for k in ("T1", "T2", "B1")}
    maps["T1"][mask], maps["T2"][mask], maps["B1"][mask] = t1, t2, b1
    pd = (sig.to(D.dtype) * torch.conj(D[idx])).sum(1)
    maps["PD"] = np.full(mask.shape, np.nan, complex)
    maps["PD"][mask] = pd.numpy()
    return maps


def _match_with_index(sig, D, T1v, T2v, B1v, chunk=256):
    Dc = torch.conj(D).T
    sig = sig.to(D.dtype)
    idx = torch.cat([torch.argmax(torch.abs(sig[i:i + chunk] @ Dc), dim=1) for i in range(0, sig.shape[0], chunk)])
    return T1v[idx].numpy(), T2v[idx].numpy(), B1v[idx].numpy(), idx


def fit_mrf_roi(scan, mask, with_b1=True, dictionary=None):
    """T1, T2 (and B1) of the ROI-mean fingerprint: dictionary match, then local refinement."""
    from .dictionary import refine
    D, T1v, T2v, B1v = mrf_dictionary(scan.meta, with_b1) if dictionary is None else dictionary
    s = torch.as_tensor(roi_signal(scan, mask))
    t1, t2, b1, _ = _match_with_index(s[None], D, T1v, T2v, B1v)
    kw, profile = mrf_model(scan.meta)
    est = refine(s.to(torch.complex128), scan.meta["flips_deg"], t1[0], t2[0], B1=b1[0] if with_b1 else None,
                 profile=profile, **kw)
    return dict(zip(("T1", "T2", "B1"), est))


# ---------------------------------------------------------------------------------------- compare
def compare(ir, mese, mrf, with_b1=True, max_dist_mm=10.0, pixel_maps=True):
    """Per-tube T1/T2 from the references and from MRF.

    Tubes are found in each scan and paired by position (relative to the MRF scan). Returns a list of
    dicts, one per tube, with reference values, MRF values (ROI-mean fingerprint, refined) and, if
    pixel_maps, the median and IQR of the pixel-wise MRF maps; plus the maps themselves under "maps".
    """
    D = mrf_dictionary(mrf.meta, with_b1)
    maps = fit_mrf(mrf, dictionary=D, with_b1=with_b1) if pixel_maps else None
    p_ir = dict(pair_tubes(mrf.tubes, ir.tubes, max_dist_mm))
    p_me = dict(pair_tubes(mrf.tubes, mese.tubes, max_dist_mm))
    rows = []
    for i, tube in enumerate(mrf.tubes):
        row = {"tube": i + 1, "centre_mm": tube["centre_mm"]}
        if i in p_ir:
            row["T1_ref"] = fit_t1_ir(roi_signal(ir, ir.tubes[p_ir[i]]["mask"]), ir.meta["TI_ms"])
        if i in p_me:
            row["T2_ref"] = fit_t2_mese(roi_signal(mese, mese.tubes[p_me[i]]["mask"]), mese.meta["TE_ms"])
        est = fit_mrf_roi(mrf, tube["mask"], with_b1, D)
        row.update({"T1_mrf": est["T1"], "T2_mrf": est["T2"]})
        if with_b1:
            row["B1_mrf"] = est["B1"]
        if maps is not None:
            for p in ("T1", "T2"):
                v = maps[p][tube["mask"]]
                row[f"{p}_mrf_median"] = float(np.median(v))
                row[f"{p}_mrf_iqr"] = float(np.subtract(*np.percentile(v, [75, 25])))
        for p in ("T1", "T2"):
            if f"{p}_ref" in row:
                row[f"{p}_diff_pct"] = 100 * (row[f"{p}_mrf"] / row[f"{p}_ref"] - 1)
        rows.append(row)
    return {"tubes": rows, "maps": maps}


def format_table(result):
    """Plain-text table of compare() output."""
    lines = [f"{'tube':>4} {'T1 ref':>8} {'T1 MRF':>8} {'diff':>7} {'T2 ref':>8} {'T2 MRF':>8} {'diff':>7}"
             + (f" {'B1':>5}" if "B1_mrf" in result["tubes"][0] else "")]
    for r in result["tubes"]:
        f = lambda k, w=8, d=0: (f"{r[k]:{w}.{d}f}" if k in r else " " * (w - 1) + "-")
        lines.append(f"{r['tube']:>4} {f('T1_ref')} {f('T1_mrf')} {f('T1_diff_pct', 6, 1)}% {f('T2_ref')} "
                     f"{f('T2_mrf')} {f('T2_diff_pct', 6, 1)}%" + (f" {r['B1_mrf']:5.2f}" if 'B1_mrf' in r else ""))
    return "\n".join(lines)
