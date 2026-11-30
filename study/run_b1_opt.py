"""Optimize 100-pulse trains with B1 as an extra unknown (B1-aware design) at the given fields."""
import sys, time
import numpy as np
import torch
from lfmrf import *
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)

for B0 in [float(x) for x in sys.argv[1].split(",")]:
    t0 = time.time()
    f, info = optimize(B0, 100, n_starts=4, iters=400, seed=1, with_b1=True)
    torch.save({"flips": f, "info": info, "B0": B0, "N": 100}, f"results/b1opt_B{B0}_N100.pt")
    print(f"B0={B0} loss={info['loss_starts'].min():.4f} starts={np.round(info['loss_starts'], 4)} {time.time() - t0:.0f}s", flush=True)
