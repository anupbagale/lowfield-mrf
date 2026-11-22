import sys, time, torch, numpy as np
torch.set_num_threads(1)
from lfmrf import *
torch.set_default_dtype(torch.float64)
fields = [float(x) for x in sys.argv[1].split(",")]
Ns = [25, 50, 100, 200, 400]
for B0 in fields:
    for N in Ns:
        t0 = time.time()
        f, info = optimize(B0, N, n_starts=4, iters=400, seed=1)
        torch.save({"flips": f, "info": info, "B0": B0, "N": N}, f"results/opt_B{B0}_N{N}.pt")
        print(f"B0={B0} N={N} loss={info['loss_starts'].min():.4f} starts={np.round(info['loss_starts'],4)} {time.time()-t0:.0f}s", flush=True)
