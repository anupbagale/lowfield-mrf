"""Command-line interface: design an optimized MRF train and export it.

Examples
--------
    lfmrf design --field 0.05 --n 100 --out my_protocol
    lfmrf design --field 0.05 --n 100 --segmented --pulseq --out my_protocol
    lfmrf design --t1 275 327 --t2 102 102 --n 150 --amax 120 --out custom
    lfmrf kit --hardware halbach-50mT --max-grad 8 --out my_kit
    lfmrf tissues
"""
import argparse
import json
import sys
import time

import numpy as np
import torch

from .tissues import FIELDS, TISSUES, SOURCES, field_tissues, DT
from .crb import crb
from .optimize import optimize, optimize_periodic


def _design(a):
    if a.t1 or a.t2:
        if not (a.t1 and a.t2) or len(a.t1) != len(a.t2):
            sys.exit("--t1 and --t2 must be given together with the same number of values")
        T1, T2 = torch.tensor(a.t1, dtype=DT), torch.tensor(a.t2, dtype=DT)
        label = "custom tissues"
    else:
        if a.field not in FIELDS:
            sys.exit(f"--field must be one of {FIELDS} (or give --t1/--t2)")
        T1, T2 = field_tissues(a.field)
        label = f"WM and GM at {a.field} T"
    TE = a.te
    if a.pulseq and TE is None:
        from .pulseq import min_timing
        TE = round(min_timing(B0=a.field, max_grad=a.max_grad, max_slew=a.max_slew)[0] * 1e3, 2)
        print(f"Using the minimum TE of the Pulseq readout: {TE} ms")
    TE = 3.0 if TE is None else TE
    common = dict(T1=T1, T2=T2, n_starts=a.starts, iters=a.iters, amax=a.amax, seed=a.seed, TR=a.tr, TE=TE)
    t0 = time.time()
    print(f"Optimizing N = {a.n} flips for {label} ({'segmented' if a.segmented else 'single shot'}) ...")
    if a.segmented:
        flips, trec, info = optimize_periodic(B0=a.field, N=a.n, **common)
    else:
        flips, info = optimize(B0=a.field, N=a.n, **common)
        trec = a.trec
    with torch.no_grad():
        r = crb(flips[None], T1, T2, Trec=trec if a.segmented else None, TR=a.tr, TE=TE)
    meta = {"tissues": label, "T1_ms": T1.tolist(), "T2_ms": T2.tolist(), "N": a.n, "TR_ms": a.tr, "TE_ms": TE,
            "segmented": a.segmented, "Trec_ms": trec, "amax_deg": a.amax,
            "rel_std_at_sigma1": {"T1": r["T1"][0].tolist(), "T2": r["T2"][0].tolist()},
            "loss_starts": np.asarray(info["loss_starts"]).tolist(), "runtime_s": round(time.time() - t0, 1)}
    np.savetxt(f"{a.out}_flips.txt", flips.numpy(), fmt="%.4f",
               header=f"flip angles (deg); N={a.n} TR={a.tr} ms TE={TE} ms; Trec={trec} ms")
    if a.pulseq:
        from .pulseq import build_mrf_seq
        seq, _ = build_mrf_seq(flips.numpy(), B0=a.field, TR=a.tr * 1e-3, TE=TE * 1e-3, Trec=trec / 1000,
                               max_grad=a.max_grad, max_slew=a.max_slew, Nx=a.matrix, Ny=a.matrix)
        ok, _ = seq.check_timing()
        seq.write(f"{a.out}.seq")
        meta.update({"pulseq_file": f"{a.out}.seq", "timing_ok": bool(ok), "scan_time_s": float(seq.duration()[0])})
    with open(f"{a.out}.json", "w") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "loss_starts"}, indent=1))
    print(f"Wrote {a.out}_flips.txt, {a.out}.json" + (f", {a.out}.seq" if a.pulseq else ""))


def _kit(a):
    from .hardware import get_hardware
    from .kit import make_kit
    over = {k: v for k, v in {"B0": a.b0, "max_grad": a.max_grad, "max_slew": a.max_slew,
                              "rf_dead_time": None if a.rf_dead_time is None else a.rf_dead_time * 1e-6,
                              "rf_ringdown_time": None if a.rf_ringdown is None else a.rf_ringdown * 1e-6,
                              "adc_dead_time": None if a.adc_dead_time is None else a.adc_dead_time * 1e-6}.items()
            if v is not None}
    hw = get_hardware(a.hardware, **over)
    if over:
        from dataclasses import replace
        hw = replace(hw, name=f"{hw.name} (modified)", description="Profile modified on the command line: "
                     + ", ".join(f"{k}={v}" for k, v in over.items()))
    s = make_kit(a.out, hardware=hw, include_sinc=not a.no_sinc)
    for k, v in s["sequences"].items():
        print(f"{v['file']:<15} {v['minutes']:5.1f} min" + "".join(f"\n    note: {n}" for n in v["notes"]))
    print(f"total {s['total_minutes']} min; wrote {a.out}/ (see SCAN_PROTOCOL.md)")


def _tissues(_):
    for b in FIELDS:
        wm, gm = TISSUES[b]["WM"], TISSUES[b]["GM"]
        print(f"{b:>5} T  WM {wm[0]:6.0f}/{wm[1]:4.0f} ms  GM {gm[0]:6.0f}/{gm[1]:4.0f} ms   {SOURCES[b]}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="lfmrf", description="Low-field MR fingerprinting sequence design")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("design", help="optimize a flip-angle train and export it")
    d.add_argument("--field", type=float, default=0.05, help=f"field strength in T, one of {FIELDS}")
    d.add_argument("--t1", type=float, nargs="+", help="custom tissue T1 values (ms)")
    d.add_argument("--t2", type=float, nargs="+", help="custom tissue T2 values (ms)")
    d.add_argument("--n", type=int, default=100, help="train length (number of TRs)")
    d.add_argument("--tr", type=float, default=10.0, help="TR in ms")
    d.add_argument("--te", type=float, default=None, help="TE in ms (default 3, or the Pulseq minimum)")
    d.add_argument("--amax", type=float, default=90.0, help="maximum flip angle in degrees")
    d.add_argument("--segmented", action="store_true", help="optimize flips + recovery for repeated trains")
    d.add_argument("--trec", type=float, default=1000.0, help="recovery delay in ms (single-shot designs)")
    d.add_argument("--starts", type=int, default=4, help="random starts")
    d.add_argument("--iters", type=int, default=400, help="optimizer iterations")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--pulseq", action="store_true", help="also write a Pulseq .seq file")
    d.add_argument("--matrix", type=int, default=80, help="Pulseq matrix size")
    d.add_argument("--max-grad", type=float, default=15.0, help="Pulseq max gradient, mT/m")
    d.add_argument("--max-slew", type=float, default=20.0, help="Pulseq max slew rate, T/m/s")
    d.add_argument("--out", default="lfmrf_design", help="output file prefix")
    d.set_defaults(func=_design)
    k = sub.add_parser("kit", help="write the phantom scan kit (.seq + .json files) for a scanner")
    k.add_argument("--hardware", default="default", help="profile name: default, halbach-50mT or osi2one-48mT")
    k.add_argument("--b0", type=float, help="field strength in T")
    k.add_argument("--max-grad", type=float, help="max gradient, mT/m")
    k.add_argument("--max-slew", type=float, help="max slew rate, T/m/s")
    k.add_argument("--rf-dead-time", type=float, help="RF dead time, us")
    k.add_argument("--rf-ringdown", type=float, help="RF ring-down time, us")
    k.add_argument("--adc-dead-time", type=float, help="ADC dead time, us")
    k.add_argument("--no-sinc", action="store_true", help="skip the slice-selective MRF variant")
    k.add_argument("--out", default="lfmrf_kit", help="output folder")
    k.set_defaults(func=_kit)
    t = sub.add_parser("tissues", help="list the built-in tissue relaxation times")
    t.set_defaults(func=_tissues)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":  # pragma: no cover
    main()
