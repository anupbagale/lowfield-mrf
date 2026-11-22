import time, torch, numpy as np
torch.set_num_threads(1)
from lfmrf import *
torch.set_default_dtype(torch.float64)
N = 200
jobs = [("sar3T_capped", 3.0, dict(rms_max=40.0)),
        ("sar1.5T_capped", 1.5, dict(rms_max=80.0)),
        ("b1aware_0.05", 0.05, dict(with_b1=True)),
        ("lowcap_0.05", 0.05, dict(rms_max=40.0)),
        ("amax60_0.05", 0.05, dict(amax=60.0))]
for name, B0, kw in jobs:
    t0 = time.time()
    f, info = optimize(B0, N, n_starts=4, iters=400, seed=1, **kw)
    torch.save({"flips": f, "info": info, "B0": B0, "N": N, "kw": kw}, f"results/extra_{name}.pt")
    print(f"{name} loss={info['loss_starts'].min():.4f} {time.time()-t0:.0f}s", flush=True)
