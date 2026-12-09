"""The phantom scan kit: every file a low-field group needs to scan a phantom with this protocol.

``make_kit(folder, hardware=...)`` writes, for one hardware profile:

* ``mrf_block.seq``  optimized 50 mT MRF train, non-selective block pulses (the main experiment)
* ``mrf_sinc.seq``   the same train with slice-selective sinc pulses (tests the slice-profile model)
* ``ir_se.seq``      inversion-recovery spin echo, reference T1
* ``mese.seq``       multi-echo spin echo, reference T2
* one ``.json`` per sequence with the parameters and the ADC labels the analysis needs
* ``kit_summary.json`` and ``SCAN_PROTOCOL.md`` with scan times and the hardware limits used

The MRF flip angles are the 50 mT design from notebook 04 (100 pulses, recovery 0.78 s). If the
hardware forces a longer TR (sinc pulses on weak gradients), the TR is lengthened and the analysis
uses the real timing; the train is then no longer exactly optimal, which the summary reports.
"""
import json
import os
from importlib import resources

import numpy as np

from .hardware import get_hardware, GAMMA_HZ_PER_T
from .pulseq import build_mrf_seq
from .refseq import build_ir_se_seq, build_mese_seq

DEFAULT_TRAIN_TRec_s = 0.78
DEFAULT_TRAIN_TR_s = 10e-3


def default_train():
    """The optimized 50 mT flip train (deg) shipped with the package."""
    with resources.files("lfmrf").joinpath("data/protocol_50mT_flips.txt").open() as fh:
        return np.loadtxt(fh)


def _sinc_rf_duration(hw, slice_thickness, tbw=4.0, base=1.6e-3, margin=0.9):
    """Shortest sinc duration (>= base, 0.1 ms steps) whose slice gradient fits the hardware."""
    g_max_hz = hw.max_grad * 1e-3 * GAMMA_HZ_PER_T
    need = tbw / (margin * g_max_hz * slice_thickness)
    return float(np.ceil(max(base, need) / 1e-4 - 1e-9) * 1e-4)


def _write(folder, name, seq, info, notes=None):
    ok, report = seq.check_timing()
    path = os.path.join(folder, name)
    seq.write(path + ".seq")
    meta = dict(info["meta"])
    meta.update({"seq_file": name + ".seq", "duration_s": float(seq.duration()[0]), "timing_ok": bool(ok),
                 "n_adc": int(len(next(iter(info["labels"].values())))),
                 "labels": {k: np.asarray(v).astype(int).tolist() for k, v in info["labels"].items()}})
    if notes:
        meta["notes"] = notes
    with open(path + ".json", "w") as fh:
        json.dump(meta, fh)
    if not ok:
        raise RuntimeError(f"{name}: Pulseq timing check failed: {report[:3]}")
    return meta


def make_kit(folder, hardware="default", flips=None, TR=DEFAULT_TRAIN_TR_s, Trec=DEFAULT_TRAIN_TRec_s, fov=0.22,
             mrf_matrix=80, ref_matrix=64, slice_thickness=8e-3, TIs=(0.05, 0.1, 0.2, 0.4, 0.8, 1.6), ir_Trec=1.5,
             n_echoes=32, ESP=10e-3, mese_TR=1.5, include_sinc=True, mrf_dummies=2):
    """Write the kit for one hardware profile into `folder`; returns the summary dict. Times in s."""
    hw = get_hardware(hardware)
    os.makedirs(folder, exist_ok=True)
    flips = default_train() if flips is None else np.asarray(flips, float)
    common = dict(fov=fov, hardware=hw)
    out = {}

    seq, info = build_mrf_seq(flips, TR=TR, Trec=Trec, Nx=mrf_matrix, Ny=mrf_matrix, excitation="block",
                              dummies=mrf_dummies, **common)
    out["mrf_block"] = _write(folder, "mrf_block", seq, info)

    if include_sinc:
        rf_dur = _sinc_rf_duration(hw, slice_thickness)
        kw = dict(Trec=Trec, Nx=mrf_matrix, Ny=mrf_matrix, excitation="sinc", rf_dur=rf_dur,
                  slice_thickness=slice_thickness, dummies=mrf_dummies, **common)
        _, probe = build_mrf_seq(flips[:2], TR=1.0, n_lines=1, **kw)
        tr = max(TR, float(np.ceil(probe["TR_min"] / 1e-4 - 1e-9) * 1e-4))
        notes = []
        if rf_dur > 1.6e-3:
            notes.append(f"sinc pulse lengthened to {rf_dur * 1e3:.1f} ms to fit the slice gradient")
        if tr > TR + 1e-9:
            notes.append(f"TR lengthened from {TR * 1e3:.1f} to {tr * 1e3:.1f} ms; the train was designed for "
                         f"{TR * 1e3:.1f} ms, so it is no longer exactly optimal")
        seq, info = build_mrf_seq(flips, TR=tr, **kw)
        out["mrf_sinc"] = _write(folder, "mrf_sinc", seq, info, notes)

    seq, info = build_ir_se_seq(TIs=TIs, Trec=ir_Trec, Nx=ref_matrix, Ny=ref_matrix, **common)
    out["ir_se"] = _write(folder, "ir_se", seq, info)
    seq, info = build_mese_seq(n_echoes=n_echoes, ESP=ESP, TR=mese_TR, Nx=ref_matrix, Ny=ref_matrix, **common)
    out["mese"] = _write(folder, "mese", seq, info)

    summary = {"hardware": {k: getattr(hw, k) for k in ("name", "B0", "max_grad", "max_slew", "rf_dead_time",
                                                       "rf_ringdown_time", "adc_dead_time", "description")},
               "larmor_MHz": hw.larmor_hz / 1e6,
               "sequences": {k: {"file": v["seq_file"], "minutes": round(v["duration_s"] / 60, 1),
                                 "adc_events": v["n_adc"], "samples_per_adc": v["Nx"], "notes": v.get("notes", [])}
                             for k, v in out.items()},
               "total_minutes": round(sum(v["duration_s"] for v in out.values()) / 60, 1)}
    with open(os.path.join(folder, "kit_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    with open(os.path.join(folder, "SCAN_PROTOCOL.md"), "w") as fh:
        fh.write(_protocol_text(summary, out))
    return summary


def _protocol_text(summary, out):
    hw = summary["hardware"]
    rows = []
    desc = {"mrf_block": "MRF, block pulses (main experiment)", "mrf_sinc": "MRF, sinc slice-selective pulses",
            "ir_se": "Reference T1: inversion-recovery spin echo", "mese": "Reference T2: multi-echo spin echo"}
    for k, s in summary["sequences"].items():
        m = out[k]
        if k.startswith("mrf"):
            detail = f"{len(m['flips_deg'])} pulses, TR {m['TR_ms']:.1f} ms, TE {m['TE_ms']:.2f} ms, {m['Nx']}x{m['Ny']}"
        elif k == "ir_se":
            detail = f"TI {', '.join(f'{t:.0f}' for t in m['TI_ms'])} ms, TE {m['TE_ms']:.1f} ms, {m['Nx']}x{m['Ny']}"
        else:
            detail = f"{len(m['TE_ms'])} echoes, ESP {m['ESP_ms']:.1f} ms, TR {m['TR_ms']:.0f} ms, {m['Nx']}x{m['Ny']}"
        rows.append(f"| `{s['file']}` | {desc[k]} | {detail} | {s['minutes']} | {s['adc_events']} x {s['samples_per_adc']} |")
        rows += [f"|  | note: {n} |  |  |  |" for n in s["notes"]]
    return f"""# Scan protocol: lowfield-mrf phantom kit

Generated by `lfmrf.kit.make_kit` for the hardware profile **{hw['name']}**.

| Setting | Value |
| --- | --- |
| B0 | {hw['B0'] * 1e3:.1f} mT (Larmor {summary['larmor_MHz']:.3f} MHz) |
| Max gradient | {hw['max_grad']} mT/m |
| Max slew rate | {hw['max_slew']} T/m/s |
| RF dead / ring-down time | {hw['rf_dead_time'] * 1e6:.0f} / {hw['rf_ringdown_time'] * 1e6:.0f} us |
| ADC dead time | {hw['adc_dead_time'] * 1e6:.0f} us |

{hw['description']}
If these are not your scanner's limits, please regenerate the kit with your values (see docs/scan_kit.md).

## Sequences

| File | Purpose | Main parameters | Minutes | ADC events x samples |
| --- | --- | --- | --- | --- |
{chr(10).join(rows)}

Total: about {summary['total_minutes']} minutes. All images are 2D, field of view {out['mrf_block']['fov_m'] * 1e3:.0f} mm.
Block-pulse sequences are non-selective (projection along z): place the tubes along z.

## What to send back

For each sequence: the raw complex samples of every ADC event in the order they were played
(any array format: .npy, .npz or .mat), the number of receive coils and readout oversampling if any,
the actual Larmor frequency, and any change you made to the files. The matching `.json` file
describes the data layout, so no reordering is needed.
"""
