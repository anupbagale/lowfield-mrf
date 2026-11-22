"""Segmented efficiency of the single-shot-optimized trains, scanning the recovery delay (no re-optimization)."""
import json, torch, numpy as np
torch.set_num_threads(1)
from lfmrf import *
torch.set_default_dtype(torch.float64)
TR = 10.0
Ns = [25, 35, 50, 70, 100, 140, 200, 280, 400]
trecs = [0, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000]
res = {}
for B0 in FIELDS:
    T1, T2 = field_tissues(B0)
    res[B0] = {}
    for N in Ns:
        f = torch.load(f"results/opt_B{B0}_N{N}.pt", weights_only=False)["flips"][None]
        best = None
        with torch.no_grad():
            for tr in trecs:
                r = crb(f, T1, T2, Trec=float(tr) if tr > 0 else 1e-6, TR=TR)
                e = float((r["T1"] ** 2 + r["T2"] ** 2).sum()) * (10 + N * TR + tr) / 1000
                if best is None or e < best[0]:
                    best = (e, tr)
        res[B0][N] = best
        print(B0, N, best, flush=True)
json.dump({str(k): {str(n): v for n, v in d.items()} for k, d in res.items()}, open("results/seg_eval.json", "w"), indent=1)
