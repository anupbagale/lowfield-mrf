"""Reference sequences for checking MRF T1/T2 values on a phantom (requires pypulseq).

* ``build_ir_se_seq``: inversion recovery with a spin-echo readout, for T1.
* ``build_mese_seq``: multi-echo spin echo (CPMG), for T2.

Both are 2D Cartesian with non-selective block pulses, so each image is a projection along z. With a
phantom of parallel tubes lying along z (the axis perpendicular to the image plane) this gives one
clean value per tube and needs no slice-selection gradients, which weak home-built gradient systems
may not manage. These are the standard reference methods for relaxometry; they are slow but robust.

Every builder returns (seq, info) like ``lfmrf.pulseq.build_mrf_seq``: info["labels"] gives the
k-space line and contrast index of every ADC event in playing order, info["meta"] the parameters
the analysis needs.
"""
import warnings

import numpy as np

from .pulseq import _pp, _round, _system

_CRUSH_AREA = 500.0        # 1/m, crusher and spoiler area along z (the projection direction)


def _readout(pp, system, fov, Nx, adc_dur):
    dk = 1 / fov
    gx = pp.make_trapezoid("x", flat_area=Nx * dk, flat_time=adc_dur, system=system)
    adc = pp.make_adc(Nx, duration=gx.flat_time, delay=gx.rise_time, system=system)
    return gx, adc


def _pe_duration(pp, system, fov, Ny):
    pe_areas = (np.arange(Ny) - Ny / 2) / fov
    return pe_areas, pp.calc_duration(pp.make_trapezoid("y", area=np.abs(pe_areas).max(), system=system))


def _tail(pp, rf):
    """Time from the RF centre to the end of its block."""
    return pp.calc_duration(rf) - rf.delay - pp.calc_rf_center(rf)[0]


def _head(pp, rf):
    """Time from the start of the RF block to the RF centre."""
    return rf.delay + pp.calc_rf_center(rf)[0]


def build_ir_se_seq(TIs=(50e-3, 100e-3, 200e-3, 400e-3, 800e-3, 1600e-3), TE=None, Trec=1.5, fov=220e-3, Nx=64,
                    Ny=64, adc_dur=3.2e-3, block_dur=0.3e-3, hardware="default", dummies=1):
    """Inversion recovery spin echo for T1 mapping.

    Each repetition: 180 (block) -> spoiler -> TI -> 90 -> TE/2 -> 180 -> TE/2 -> echo -> saturation
    (90 + spoiler), then a FIXED recovery delay Trec. Because every repetition starts from the same
    saturated state, the signal follows S(TI) = A + B exp(-TI/T1) whatever the inversion efficiency and
    even if Trec is not much longer than T1. (Without the saturation pulse, a flip-angle error leaves
    a TI-dependent longitudinal magnetization after the readout, which biases T1 when Trec ~ T1.) TI is measured between the centres of the inversion and the
    90-degree pulse. The TIs are played one after another (all lines of the first TI, then the next),
    with `dummies` repetitions without readout before each TI. Times in s.
    """
    pp = _pp()
    warnings.filterwarnings("ignore", message="Specified RF delay")
    hw, system = _system(hardware, None, None, None)
    seq = pp.Sequence(system)

    rf90 = pp.make_block_pulse(np.pi / 2, duration=block_dur, system=system, use="excitation")
    rf180 = pp.make_block_pulse(np.pi, duration=2 * block_dur, system=system, use="refocusing")
    rf_inv = pp.make_block_pulse(np.pi, duration=2 * block_dur, system=system, use="inversion")
    spoil = pp.make_trapezoid("z", area=_CRUSH_AREA, system=system)
    crush = pp.make_trapezoid("z", area=_CRUSH_AREA / 2, system=system)
    gx, adc = _readout(pp, system, fov, Nx, adc_dur)
    gx_pre = pp.make_trapezoid("x", area=gx.area / 2, system=system)     # +area/2: the 180 negates it
    pe_areas, t_pe = _pe_duration(pp, system, fov, Ny)
    t_post = max(pp.calc_duration(crush), t_pe)
    gx_spoil = pp.make_trapezoid("x", area=2 * gx.area, system=system)
    sat_spoil_t = pp.calc_duration(pp.make_trapezoid("x", area=1.5 * _CRUSH_AREA, system=system))
    n_rep = 0                                   # saturation is RF- and gradient-spoiled per repetition

    half1 = _tail(pp, rf90) + pp.calc_duration(gx_pre) + pp.calc_duration(crush) + _head(pp, rf180)
    half2 = _tail(pp, rf180) + t_post + gx.rise_time + gx.flat_time / 2
    te_min = 2 * max(half1, half2)
    TE = _round(te_min, up=True) if TE is None else TE
    if TE < te_min - 1e-9:
        raise ValueError(f"TE {TE * 1e3:.2f} ms is below the minimum {te_min * 1e3:.2f} ms")
    d1, d2 = _round(TE / 2 - half1), _round(TE / 2 - half2)
    ti_min = _tail(pp, rf_inv) + pp.calc_duration(spoil) + _head(pp, rf90)
    if min(TIs) < ti_min - 1e-9:
        raise ValueError(f"the shortest TI is {ti_min * 1e3:.2f} ms")

    lines, contrasts = [], []
    for it, TI in enumerate(TIs):
        d_ti = _round(TI - ti_min)
        for iline in range(-dummies, Ny):
            iy = iline if iline >= 0 else Ny // 2
            seq.add_block(rf_inv)
            seq.add_block(spoil)
            if d_ti > 0:
                seq.add_block(pp.make_delay(d_ti))
            seq.add_block(rf90)
            seq.add_block(gx_pre)
            if d1 > 0:
                seq.add_block(pp.make_delay(d1))
            seq.add_block(crush)
            seq.add_block(rf180)
            gy = pp.make_trapezoid("y", area=pe_areas[iy], duration=t_pe, system=system)
            seq.add_block(crush, gy, pp.make_delay(t_post))
            if d2 > 0:
                seq.add_block(pp.make_delay(d2))
            if iline >= 0:
                seq.add_block(gx, adc)
                lines.append(iy)
                contrasts.append(it)
            else:
                seq.add_block(gx)
            gy_rew = pp.make_trapezoid("y", area=-pe_areas[iy], duration=t_pe, system=system)
            seq.add_block(gx_spoil, gy_rew)
            # saturation, spoiled so that its stimulated echoes cannot build up from one repetition to the
            # next: quadratic RF phase increments and a spoiler area that changes every repetition
            n_rep += 1
            phase = np.deg2rad(117.0) * n_rep * (n_rep + 1) / 2
            seq.add_block(pp.make_block_pulse(np.pi / 2, duration=block_dur, phase_offset=phase % (2 * np.pi),
                                              system=system, use="saturation"))
            area = _CRUSH_AREA * (1 + 0.5 * ((n_rep * 0.618034) % 1))
            seq.add_block(pp.make_trapezoid("x", area=area, duration=sat_spoil_t, system=system),
                          pp.make_trapezoid("y", area=area, duration=sat_spoil_t, system=system))
            seq.add_block(pp.make_delay(_round(Trec)))

    seq.set_definition("FOV", [fov, fov, 1.0])
    seq.set_definition("Name", "lowfield_mrf_ir_se")
    meta = {"kind": "ir_se", "TI_ms": [t * 1e3 for t in TIs], "TE_ms": TE * 1e3, "Trec_ms": Trec * 1e3,
            "saturation": True,
            "Nx": Nx, "Ny": Ny, "fov_m": fov, "dummies": dummies, "B0_T": hw.B0, "hardware": hw.name}
    labels = {"line": np.asarray(lines), "contrast": np.asarray(contrasts)}
    return seq, {"TE": TE, "TE_min": te_min, "TI_min": ti_min, "labels": labels, "meta": meta}


def build_mese_seq(n_echoes=24, ESP=None, TR=1.5, fov=220e-3, Nx=64, Ny=64, adc_dur=3.2e-3, block_dur=0.3e-3,
                   hardware="default", dummies=1):
    """Multi-echo spin echo (CPMG) for T2 mapping.

    90x -> ESP/2 -> [180y -> echo] x n_echoes, every echo phase-encoded for the same line (encoded after
    each 180 and rewound before the next), crushers along z around every 180. ESP=None uses the
    shortest echo spacing the hardware allows. TR is measured between 90-degree pulses. Times in s.
    """
    pp = _pp()
    warnings.filterwarnings("ignore", message="Specified RF delay")
    hw, system = _system(hardware, None, None, None)
    seq = pp.Sequence(system)

    rf90 = pp.make_block_pulse(np.pi / 2, duration=block_dur, system=system, use="excitation")
    rf180 = pp.make_block_pulse(np.pi, duration=2 * block_dur, phase_offset=np.pi / 2, system=system,
                                use="refocusing")
    crush = pp.make_trapezoid("z", area=_CRUSH_AREA / 2, system=system)
    spoil = pp.make_trapezoid("z", area=_CRUSH_AREA, system=system)
    gx, adc = _readout(pp, system, fov, Nx, adc_dur)
    gx_pre = pp.make_trapezoid("x", area=gx.area / 2, system=system)
    pe_areas, t_pe = _pe_duration(pp, system, fov, Ny)
    t_cr = max(pp.calc_duration(crush), t_pe)                # crusher + phase encode (or rewind) block

    first = _tail(pp, rf90) + pp.calc_duration(gx_pre) + t_cr + _head(pp, rf180)
    after = _tail(pp, rf180) + t_cr + gx.rise_time + gx.flat_time / 2          # 180 centre -> echo
    before = gx.flat_time / 2 + gx.fall_time + t_cr + _head(pp, rf180)         # echo -> next 180 centre
    esp_min = 2 * max(first, after, before)
    ESP = _round(esp_min, up=True) if ESP is None else ESP
    if ESP < esp_min - 1e-9:
        raise ValueError(f"ESP {ESP * 1e3:.2f} ms is below the minimum {esp_min * 1e3:.2f} ms")
    d0, da, db = (_round(ESP / 2 - x) for x in (first, after, before))
    train = _head(pp, rf90) + ESP / 2 + n_echoes * ESP + pp.calc_duration(spoil)
    if TR < train:
        raise ValueError(f"TR {TR * 1e3:.0f} ms is shorter than the echo train ({train * 1e3:.0f} ms)")

    lines, contrasts = [], []
    for iline in range(-dummies, Ny):
        iy = iline if iline >= 0 else Ny // 2
        gy = pp.make_trapezoid("y", area=pe_areas[iy], duration=t_pe, system=system)
        gy_rew = pp.make_trapezoid("y", area=-pe_areas[iy], duration=t_pe, system=system)
        elapsed = 0.0

        def add(*events):
            nonlocal elapsed
            seq.add_block(*events)
            elapsed += pp.calc_duration(*events)

        add(rf90)
        add(gx_pre)
        if d0 > 0:
            add(pp.make_delay(d0))
        for ie in range(n_echoes):
            add(crush, pp.make_delay(t_cr)) if ie == 0 else add(crush, gy_rew, pp.make_delay(t_cr))
            add(rf180)
            add(crush, gy, pp.make_delay(t_cr))
            if da > 0:
                add(pp.make_delay(da))
            if iline >= 0:
                add(gx, adc)
                lines.append(iy)
                contrasts.append(ie)
            else:
                add(gx)
            if db > 0:
                add(pp.make_delay(db))
        add(spoil, gy_rew)
        rest = _round(TR - elapsed)
        if rest > 0:
            add(pp.make_delay(rest))

    seq.set_definition("FOV", [fov, fov, 1.0])
    seq.set_definition("Name", "lowfield_mrf_mese")
    meta = {"kind": "mese", "TE_ms": [(i + 1) * ESP * 1e3 for i in range(n_echoes)], "ESP_ms": ESP * 1e3,
            "TR_ms": TR * 1e3, "Nx": Nx, "Ny": Ny, "fov_m": fov, "dummies": dummies, "B0_T": hw.B0,
            "hardware": hw.name}
    labels = {"line": np.asarray(lines), "contrast": np.asarray(contrasts)}
    return seq, {"ESP": ESP, "ESP_min": esp_min, "labels": labels, "meta": meta}
