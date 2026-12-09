"""Export flip trains as a segmented 2D Cartesian MRF-FISP Pulseq sequence (requires pypulseq).

Each segment: non-selective inversion -> TI -> N excitations with the given flip angles. Every TR
reads the SAME k-space line and ends with an unrewound readout-direction gradient (two dephasing
cycles per voxel, FISP); phase encoding is rewound every TR. A recovery delay follows each train,
and the segment repeats once per phase-encoding line, so every time point is a fully sampled image.

Excitations are slice-selective sinc pulses by default, or non-selective block (hard) pulses with
``excitation="block"``: the image is then a projection along z, which suits a phantom of parallel
tubes and removes the slice profile from the problem.
"""
import warnings

import numpy as np


def _pp():
    try:
        import pypulseq as pp
    except ImportError as e:  # pragma: no cover
        raise ImportError("Pulseq export needs pypulseq: pip install 'lowfield-mrf[pulseq]'") from e
    return pp


def _round(t, raster=1e-5, up=False):
    return float((np.ceil(t / raster - 1e-9) if up else np.round(t / raster)) * raster)


def _system(hardware, B0, max_grad, max_slew):
    from .hardware import Hardware, get_hardware
    if hardware is None:
        hardware = Hardware("custom", B0=B0, max_grad=max_grad, max_slew=max_slew, rf_ringdown_time=30e-6)
    hw = get_hardware(hardware)
    return hw, hw.opts()


def build_mrf_seq(flips_deg, B0=0.05, TR=10e-3, TE=None, TI=10e-3, Trec=1.0, fov=220e-3, Nx=80, Ny=80,
                  slice_thickness=8e-3, max_grad=15, max_slew=20, rf_dur=1.6e-3, adc_dur=3.2e-3,
                  n_lines=None, hardware=None, excitation="sinc", block_dur=0.3e-3, dummies=0):
    """Build the sequence. Times in seconds, gradients in mT/m and T/m/s.

    TE=None uses the shortest TE the hardware allows. n_lines limits the number of segments (useful
    for quick checks). hardware: a lfmrf.hardware profile (name or Hardware); it replaces B0,
    max_grad and max_slew. excitation: "sinc" (slice-selective, rf_dur, slice_thickness) or "block"
    (non-selective hard pulses of block_dur). dummies: segments played without readout before the
    first line, so that every recorded line is in the periodic steady state.

    Returns (pypulseq.Sequence, info). info has TE, TE_min, TR_min (s), "labels" (the k-space line
    and time frame of every ADC event, in playing order) and "meta" (everything the analysis needs,
    JSON-serializable).
    """
    pp = _pp()
    warnings.filterwarnings("ignore", message="Specified RF delay")   # pypulseq raises it to the dead time
    if excitation not in ("sinc", "block"):
        raise ValueError("excitation must be 'sinc' or 'block'")
    hw, system = _system(hardware, B0, max_grad, max_slew)
    seq = pp.Sequence(system)

    def excite(fa_deg):
        fa = max(np.deg2rad(float(fa_deg)), 1e-4)
        if excitation == "block":
            return pp.make_block_pulse(flip_angle=fa, duration=block_dur, system=system, use="excitation"), None, None
        return pp.make_sinc_pulse(flip_angle=fa, duration=rf_dur, slice_thickness=slice_thickness, apodization=0.5,
                                  time_bw_product=4, system=system, return_gz=True, use="excitation")

    rf, gz, gzr = excite(10)
    exc_dur = pp.calc_duration(gz) if gz is not None else pp.calc_duration(rf)
    rf_inv = pp.make_block_pulse(flip_angle=np.pi, duration=1.0e-3, system=system, use="inversion")
    spoil_inv = pp.make_trapezoid("z", area=4 / slice_thickness, system=system)

    dk = 1 / fov
    gx = pp.make_trapezoid("x", flat_area=Nx * dk, flat_time=adc_dur, system=system)
    adc = pp.make_adc(Nx, duration=gx.flat_time, delay=gx.rise_time, system=system)
    gx_pre = pp.make_trapezoid("x", area=-gx.area / 2, system=system)
    gx_spoil = pp.make_trapezoid("x", area=2 * Nx * dk, system=system)
    pe_areas = (np.arange(Ny) - Ny / 2) * dk
    t_pe = pp.calc_duration(pp.make_trapezoid("y", area=np.abs(pe_areas).max(), system=system))

    t_pre = max(pp.calc_duration(gx_pre), pp.calc_duration(gzr) if gzr is not None else 0.0, t_pe)
    te_min = (exc_dur - pp.calc_rf_center(rf)[0] - rf.delay) + t_pre + pp.calc_duration(gx) / 2
    TE = _round(te_min, up=True) if TE is None else TE
    if TE < te_min - 1e-9:
        raise ValueError(f"TE {TE * 1e3:.2f} ms is below the minimum {te_min * 1e3:.2f} ms")
    delay_te = _round(TE - te_min)
    tr_min = exc_dur + delay_te + t_pre + pp.calc_duration(gx) + max(pp.calc_duration(gx_spoil), t_pe)
    if TR < tr_min - 1e-9:
        raise ValueError(f"TR {TR * 1e3:.2f} ms is below the minimum {tr_min * 1e3:.2f} ms")
    delay_tr = _round(TR - tr_min)
    delay_ti = _round(max(TI - pp.calc_duration(spoil_inv) - pp.calc_duration(rf_inv) / 2
                          - pp.calc_rf_center(rf)[0] - rf.delay, 1e-5))

    pulses = [excite(fa) for fa in flips_deg]
    n_seg = Ny if n_lines is None else n_lines
    lines, frames = [], []
    for iseg in range(-dummies, n_seg):
        iy = max(iseg, 0) if iseg >= 0 else Ny // 2
        seq.add_block(rf_inv)
        seq.add_block(spoil_inv)
        seq.add_block(pp.make_delay(delay_ti))
        gy_pre = pp.make_trapezoid("y", area=pe_areas[iy], duration=t_pe, system=system)
        gy_rew = pp.make_trapezoid("y", area=-pe_areas[iy], duration=t_pe, system=system)
        for n, (rf_n, gz_n, gzr_n) in enumerate(pulses):
            seq.add_block(*[e for e in (rf_n, gz_n) if e is not None])
            if delay_te > 0:
                seq.add_block(pp.make_delay(delay_te))
            seq.add_block(*[e for e in (gx_pre, gzr_n, gy_pre) if e is not None])
            if iseg >= 0:
                seq.add_block(gx, adc)
                lines.append(iy)
                frames.append(n)
            else:
                seq.add_block(gx)
            seq.add_block(gx_spoil, gy_rew)
            if delay_tr > 0:
                seq.add_block(pp.make_delay(delay_tr))
        seq.add_block(pp.make_delay(_round(Trec)))

    seq.set_definition("FOV", [fov, fov, slice_thickness])
    seq.set_definition("Name", "lowfield_mrf_fisp")
    seq.set_definition("TR", TR)
    seq.set_definition("TE", TE)
    seq.set_definition("TI", TI)
    seq.set_definition("TrainLength", len(flips_deg))
    # time from the end of the train to the next inversion centre (the "Trec" of epg_periodic)
    trec_eff = _round(Trec) + rf_inv.delay + pp.calc_rf_center(rf_inv)[0]
    meta = {"kind": "mrf", "excitation": excitation, "flips_deg": [float(f) for f in flips_deg],
            "TR_ms": TR * 1e3, "TE_ms": TE * 1e3, "TI_ms": TI * 1e3, "Trec_ms": trec_eff * 1e3,
            "Nx": Nx, "Ny": Ny, "fov_m": fov, "dummies": dummies, "B0_T": hw.B0, "hardware": hw.name,
            "rf_dur_s": rf_dur if excitation == "sinc" else block_dur,
            "slice_thickness_m": slice_thickness if excitation == "sinc" else None}
    labels = {"line": np.asarray(lines), "frame": np.asarray(frames)}
    return seq, {"TE": TE, "TE_min": te_min, "TR_min": tr_min, "labels": labels, "meta": meta}


def min_timing(**kw):
    """Shortest TE and TR (s) the readout allows for the given hardware/geometry keywords."""
    _, t = build_mrf_seq(np.full(2, 10.0), n_lines=1, TR=1.0, **kw)
    return t["TE_min"], t["TR_min"]
