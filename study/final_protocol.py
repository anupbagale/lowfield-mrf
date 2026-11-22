"""Final 50 mT protocol: optimize with the exact timing achievable by the Pulseq sequence, then export .seq."""
import json, warnings
warnings.filterwarnings("ignore")
import numpy as np, torch
torch.set_num_threads(1)
from lfmrf import *
torch.set_default_dtype(torch.float64)
from lfmrf.pulseq import build_mrf_seq

TR, N, B0 = 10.0, 100, 0.05
_, t = build_mrf_seq(np.full(N, 30.0), n_lines=1)
TE = round(t["TE"] * 1e3, 2)
f, trec, info = optimize_periodic(B0, N, n_starts=3, iters=300, seed=3, TR=TR, TE=TE)
trec_s = round(trec / 1000, 2)
T1, T2 = field_tissues(B0)
with torch.no_grad():
    r = crb(f[None], T1, T2, Trec=trec, TR=TR, TE=TE)
seq, t = build_mrf_seq(f.numpy(), B0=B0, TR=TR * 1e-3, TE=t["TE"], Trec=trec_s)
ok, rep = seq.check_timing()
seq.write("results/lowfield_mrf_50mT.seq")
np.savetxt("results/lowfield_mrf_50mT_flips.txt", f.numpy(), fmt="%.3f", header=f"flip angles (deg), N={N}, TR={TR} ms, TE={TE} ms, Trec={trec_s} s")
meta = {"N": N, "TR_ms": TR, "TE_ms": TE, "Trec_s": trec_s, "timing_ok": bool(ok), "duration_s": float(seq.duration()[0]),
        "segment_s": (10 + N * TR) / 1000 + trec_s, "matrix": "80x80, FOV 220 mm, 8 mm slice",
        "crb_rel_sigma1": {k: v[0].tolist() for k, v in r.items()}}
json.dump(meta, open("results/final_protocol.json", "w"), indent=1)
print(meta)
