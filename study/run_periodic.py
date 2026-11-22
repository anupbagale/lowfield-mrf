import sys, time, torch, numpy as np
torch.set_num_threads(1)
from lfmrf import *
torch.set_default_dtype(torch.float64)
fields = [float(x) for x in sys.argv[1].split(",")]
for B0 in fields:
    for N in [50, 100, 200]:
        t0 = time.time()
        f, trec, info = optimize_periodic(B0, N, n_starts=3, iters=300, seed=2)
        torch.save({"flips": f, "trec": trec, "info": info, "B0": B0, "N": N}, f"results/per_B{B0}_N{N}.pt")
        print(f"B0={B0} N={N} eff={info['loss_starts'].min():.3f} Trec={trec:.0f}ms starts={np.round(info['loss_starts'],3)} trecs={np.round(info['trec_starts'])} {time.time()-t0:.0f}s", flush=True)
