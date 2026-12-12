"""Optimize flip trains under the settings of the Leiden 50 mT MRF protocol and under this project's settings.

The Leiden protocol (O'Reilly et al., MAGMA 2023;36:499-512) is a 3D FISP MRF scan with 240 pulses,
TR 12 ms, TE 6 ms, flip angles up to 60 degrees and 0.5 s between trains. Its flip-angle values are
not published, so the trains here are OUR optimizations under its published settings, not the Leiden
train. All designs use the segmented steady state with carry-over (epg_segmented) and the same
objective: (sum of relative CRB variances of T1 and T2) x (segment duration).

Usage: python leiden_opt.py <config>   (configs below; results/leiden_<config>.pt)
"""
import sys, time, torch
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
from lfmrf import optimize_periodic, field_tissues
from lfmrf.simulate import TUBES_50MT

BRAIN = field_tissues(0.05)
TUBES = (torch.tensor([t[0] for t in TUBES_50MT]), torch.tensor([t[1] for t in TUBES_50MT]))
LEIDEN = dict(N=240, TR=12.0, TE=6.0, amax=60.0, trec_fixed=500.0)
OURS = dict(N=100, TR=10.0, TE=4.13, amax=90.0, trec_fixed=None)
CONFIGS = {
    "leiden_brain":   (LEIDEN, BRAIN),
    "leiden_tubes":   (LEIDEN, TUBES),
    "ours_brain":     (OURS, BRAIN),
    "ours_tubes":     (OURS, TUBES),
    "N240_a90_brain": (dict(LEIDEN, amax=90.0), BRAIN),                 # Leiden settings, larger flips
    "N100_a60_brain": (dict(OURS, amax=60.0), BRAIN),                   # our settings, smaller flips
    "N240_trec_brain": (dict(LEIDEN, trec_fixed=None), BRAIN),          # Leiden settings, optimized recovery
}

name = sys.argv[1]
cfg, (T1, T2) = CONFIGS[name]
t0 = time.time()
long = cfg["N"] > 100 or name.endswith("_tubes")   # these converge more slowly: more starts and iterations
f, trec, info = optimize_periodic(0.05, cfg["N"], T1=T1, T2=T2, n_starts=6 if long else 3,
                                  iters=600 if long else 300, seed=7, TR=cfg["TR"],
                                  TE=cfg["TE"], amax=cfg["amax"], trec_fixed=cfg["trec_fixed"], trec_init=600.0,
                                  segments="auto")
torch.save({"flips": f, "trec": trec, "cfg": cfg, "T1": T1, "T2": T2, "info": info,
            "minutes": (time.time() - t0) / 60}, f"results/leiden_{name}.pt")
print(name, f"Trec {trec:.0f} ms, loss {info['loss_starts'].round(3)}, {(time.time() - t0) / 60:.1f} min")
