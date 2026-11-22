import time, torch, numpy as np, json
torch.set_num_threads(1)
from lfmrf import *
torch.set_default_dtype(torch.float64)
TR = 10.0
for B0, N in [(3.0, 560), (3.0, 800), (1.5, 560), (0.55, 560)]:
    t0 = time.time()
    f, info = optimize(B0, N, n_starts=3, iters=300, seed=1)
    torch.save({"flips": f, "info": info, "B0": B0, "N": N}, f"results/opt_B{B0}_N{N}.pt")
    print(f"opt B0={B0} N={N} loss={info['loss_starts'].min():.4f} {time.time()-t0:.0f}s", flush=True)
# extended recovery grid for the high-N trains
trecs = [500, 1000, 1500, 2000, 3000, 4000, 5000, 6500, 8000, 10000, 12000]
out = {}
for B0, Ns in [(0.55, [200, 280, 400, 560]), (1.5, [200, 280, 400, 560]), (3.0, [200, 280, 400, 560, 800])]:
    T1, T2 = field_tissues(B0)
    for N in Ns:
        f = torch.load(f"results/opt_B{B0}_N{N}.pt", weights_only=False)["flips"][None]
        best = None
        with torch.no_grad():
            for tr in trecs:
                r = crb(f, T1, T2, Trec=float(tr), TR=TR)
                e = float((r["T1"] ** 2 + r["T2"] ** 2).sum()) * (10 + N * TR + tr) / 1000
                if best is None or e < best[0]:
                    best = (e, tr)
        out[f"{B0}_{N}"] = best
        print("seg", B0, N, best, flush=True)
json.dump(out, open("results/seg_eval_long.json", "w"), indent=1)
