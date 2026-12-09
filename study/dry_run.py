"""Dry run of the phantom scan kit with an independent simulator (MRzero).

1. Write the kit for the default hardware profile.
2. Simulate all four .seq files with MRzero on the 6-tube phantom:
   "ideal"     perfect B0 and B1, no noise (high-accuracy MRzero settings)
   "realistic" B1 = 0.9 with a +-5% gradient, a +-100 Hz quadratic B0 field and noise (first-echo SNR ~50)
3. Reconstruct, find tubes, fit the references (IR-SE, MESE) and match the MRF data.
4. Compare the MRzero fingerprints with three EPG models: the Z[0]-only periodic model used up to
   v0.5, the segmented model with longitudinal carry-over (v0.6), on the ideal data.

Run from the study folder:  python dry_run.py && python fig_dry_run.py
(needs MRzeroCore; about 15 minutes on a 2-core CPU)
"""
import json, time
import numpy as np, torch
from lfmrf import analysis as A
from lfmrf.kit import make_kit
from lfmrf.simulate import tube_phantom, simulate_mrzero, TUBES_50MT
from lfmrf.epg import epg_periodic, epg_segmented

KIT = "../kit/default"
NOISE = 3.5
ACCURATE = dict(max_state_count=500, min_state_mag=1e-6, min_signal=1e-4)
NAMES = ("ir_se", "mese", "mrf_block")

t_start = time.time()
make_kit(KIT, hardware="default", include_sinc=True)
metas = {n: A.load_meta(f"{KIT}/{n}.json") for n in NAMES}


def tube_index(centre):
    y, x = centre
    return int(round(np.arctan2(y, x) / (2 * np.pi / len(TUBES_50MT)))) % len(TUBES_50MT)


def run(case, b0, b1, noise, sim_kw):
    ph = tube_phantom(b0_hz=b0, b1=b1)
    rng = np.random.default_rng(1)
    scans = {}
    for n in NAMES:
        t0 = time.time()
        raw = simulate_mrzero(f"{KIT}/{n}.seq", ph, metas[n]["Nx"], **(sim_kw if n.startswith("mrf") else {}))
        if noise:
            raw = raw + noise / np.sqrt(2) * (rng.standard_normal(raw.shape) + 1j * rng.standard_normal(raw.shape))
        s = A.reconstruct(raw, metas[n])
        s.tubes = A.find_tubes(s)
        scans[n] = s
        print(f"{case}: simulated {n} in {time.time() - t0:.0f} s", flush=True)
    res = A.compare(scans["ir_se"], scans["mese"], scans["mrf_block"])
    rows = []
    for r in res["tubes"]:
        t1, t2 = TUBES_50MT[tube_index(r["centre_mm"])]
        rows.append({k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}
                    | {"T1_true": t1, "T2_true": t2, "centre_mm": [float(c) for c in r["centre_mm"]]})
    print(A.format_table(res), flush=True)
    return scans, res, rows


scans_i, res_i, rows_i = run("ideal", 0.0, 1.0, 0.0, ACCURATE)
scans_r, res_r, rows_r = run("realistic", 100.0, 0.9, NOISE, {})

# fingerprint agreement: MRzero (ideal, accurate) vs the two EPG models
mrf = scans_i["mrf_block"]
kw, _ = A.mrf_model(mrf.meta)
kw.pop("inversion")
f = torch.tensor(mrf.meta["flips_deg"])[None]
model_rows = []
for t in mrf.tubes:
    t1, t2 = TUBES_50MT[tube_index(t["centre_mm"])]
    sig = A.roi_signal(mrf, t["mask"])
    T1, T2 = torch.tensor([[t1]]), torch.tensor([[t2]])
    err = {}
    for name, e in (("periodic_v05", epg_periodic(f, T1, T2, **kw)), ("segmented_v06", epg_segmented(f, T1, T2, **kw))):
        e = e[0, 0].numpy()
        c = np.vdot(e, sig) / np.vdot(e, e)
        err[name] = float(np.linalg.norm(sig / c - e) / np.linalg.norm(e))
    model_rows.append({"T1": t1, "T2": t2, **err})
model_rows.sort(key=lambda r: r["T1"])
for r in model_rows:
    print(f"T1 {r['T1']:5.0f} T2 {r['T2']:4.0f}: MRzero vs periodic {100 * r['periodic_v05']:.2f}%, "
          f"vs segmented {100 * r['segmented_v06']:.2f}%")

mrf_r, maps = scans_r["mrf_block"], res_r["maps"]
y, x = mrf_r.coords_mm()
np.savez_compressed("results/dry_run_maps.npz", mag=A.magnitude_image(mrf_r), T1=maps["T1"], T2=maps["T2"],
                    B1=maps["B1"], y_mm=y, x_mm=x)
json.dump({"noise_sigma": NOISE, "ideal": rows_i, "realistic": rows_r, "model_check": model_rows,
           "mrzero_settings_ideal": ACCURATE, "runtime_min": round((time.time() - t_start) / 60, 1)},
          open("results/dry_run.json", "w"), indent=1)

print(f"done in {(time.time() - t_start) / 60:.1f} min")
