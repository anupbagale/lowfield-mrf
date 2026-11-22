import time, torch
torch.set_num_threads(1)
from lfmrf import *
torch.set_default_dtype(torch.float64)
for name, B0, kw in [("amax180_0.05", 0.05, dict(amax=180.0)), ("amax180_3T_capped", 3.0, dict(amax=180.0, rms_max=40.0)),
                     ("amax180_3T", 3.0, dict(amax=180.0))]:
    t0 = time.time()
    f, info = optimize(B0, 200, n_starts=4, iters=400, seed=1, **kw)
    torch.save({"flips": f, "info": info, "B0": B0, "N": 200, "kw": kw}, f"results/extra_{name}.pt")
    print(f"{name} loss={info['loss_starts'].min():.4f} {time.time()-t0:.0f}s", flush=True)
