"""Optimize flip angles with exactly Jiang 2015's length and TRs (1000 pulses, 13.1 s) at each field."""
import sys, time
import numpy as np
import torch
from lfmrf import *
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)

_, TR_J = jiang2015_pattern()
for B0 in [float(x) for x in sys.argv[1].split(",")]:
    t0 = time.time()
    f, info = optimize(B0, 1000, n_starts=3, iters=300, seed=1, TR=TR_J)
    torch.save({"flips": f, "info": info, "B0": B0, "N": 1000, "TR": TR_J}, f"results/jiangmatched_B{B0}.pt")
    print(f"B0={B0} loss={info['loss_starts'].min():.4f} starts={np.round(info['loss_starts'], 4)} {time.time() - t0:.0f}s", flush=True)
