"""Validation at 50 mT: Monte Carlo dictionary matching, digital brain phantom, B1 robustness."""
import json, time, sys
import numpy as np
import torch
torch.set_num_threads(1)
from lfmrf import *
torch.set_default_dtype(torch.float64)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
TR, TE = 10.0, 3.0
B0 = 0.05
SIGMA = 0.02
T1w, T2w = field_tissues(B0)

def load(B, n):
    return torch.load(f"results/opt_B{B}_N{n}.pt", weights_only=False)["flips"]

SCHED = {
    "Optimized for 50 mT": load(0.05, N),
    "Optimized for 3 T": load(3.0, N),
    "Sinusoidal (MRF-FISP-like)": sinusoidal_schedule(N)[0],
}
out = {"N": N, "sigma": SIGMA}

# ---------------- 1. Monte Carlo vs CRB (WM, GM) ----------------
torch.manual_seed(0)
mc = {}
for name, f in SCHED.items():
    t0 = time.time()
    D, T1v, T2v, _ = make_dictionary(f, (150, 600), (40, 250), step=0.01, TR=TR, TE=TE)
    r = crb(f[None], T1w, T2w, sigma=SIGMA, TR=TR, TE=TE)
    res = {}
    for i, tis in enumerate(["WM", "GM"]):
        with torch.no_grad():
            clean = epg_fisp(f[None], T1w[i].view(1, 1), T2w[i].view(1, 1), TR=TR, TE=TE)[0]
        noisy = clean + SIGMA * (torch.randn(1000, N) + 1j * torch.randn(1000, N))
        T1e, T2e = match(noisy, D, T1v, T2v)
        res[tis] = {"T1_mean": T1e.mean().item(), "T2_mean": T2e.mean().item(),
                    "T1_std_rel_MC": (T1e.std() / T1w[i]).item(), "T2_std_rel_MC": (T2e.std() / T2w[i]).item(),
                    "T1_std_rel_CRB": r["T1"][0, i].item(), "T2_std_rel_CRB": r["T2"][0, i].item()}
    mc[name] = res
    print(name, json.dumps(res, indent=None), f"{time.time()-t0:.0f}s", flush=True)
out["monte_carlo"] = mc

# ---------------- 2. Digital brain phantom ----------------
def brain_phantom(n=128):
    y, x = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    lab = np.zeros((n, n), int)                         # 0 background, 1 CSF, 2 GM, 3 WM
    head = (x / 0.80) ** 2 + (y / 0.92) ** 2
    theta = np.arctan2(y, x)
    wav = 0.035 * np.sin(14 * theta) + 0.02 * np.sin(23 * theta + 1)
    lab[head < 1.0] = 1                                  # outer CSF
    lab[head < (0.90 + wav) ** 2] = 2                    # cortex
    lab[head < (0.72 + 0.8 * wav) ** 2] = 3              # white matter
    for cx in (-0.12, 0.12):                             # lateral ventricles
        lab[((x - cx) / 0.07) ** 2 + ((y + 0.05) / 0.28) ** 2 < 1] = 1
    for cx in (-0.30, 0.30):                             # deep grey nuclei
        lab[((x - cx) / 0.10) ** 2 + ((y - 0.05) / 0.13) ** 2 < 1] = 2
    return lab

lab = brain_phantom()
T1map = np.zeros(lab.shape); T2map = np.zeros(lab.shape); PD = np.zeros(lab.shape)
for k, (t1, t2, pd) in {1: (*CSF, 1.0), 2: (T1w[1].item(), T2w[1].item(), 0.80),
                         3: (T1w[0].item(), T2w[0].item(), 0.69)}.items():
    T1map[lab == k], T2map[lab == k], PD[lab == k] = t1, t2, pd
mask = lab > 0
np.savez("results/phantom_truth.npz", lab=lab, T1=T1map, T2=T2map, PD=PD)

phantom = {}
torch.manual_seed(1)
for name, f in SCHED.items():
    t0 = time.time()
    D, T1v, T2v, _ = make_dictionary(f, (100, 5000), (20, 2500), step=0.015, TR=TR, TE=TE)
    fp = {}
    with torch.no_grad():
        for k in (1, 2, 3):
            t1 = torch.tensor([[T1map[lab == k][0]]]); t2 = torch.tensor([[T2map[lab == k][0]]])
            fp[k] = epg_fisp(f[None], t1, t2, TR=TR, TE=TE)[0, 0]
    idx = np.flatnonzero(mask)
    sig = torch.stack([PD.flat[i] * fp[lab.flat[i]] for i in idx])
    sig = sig + SIGMA * (torch.randn(sig.shape) + 1j * torch.randn(sig.shape))
    T1e, T2e = match(sig, D, T1v, T2v)
    T1img = np.zeros(lab.shape); T2img = np.zeros(lab.shape)
    T1img.flat[idx] = T1e.numpy(); T2img.flat[idx] = T2e.numpy()
    stats = {}
    for k, tis in ((2, "GM"), (3, "WM"), (1, "CSF")):
        m = lab == k
        stats[tis] = {"T1_mean": float(T1img[m].mean()), "T1_cv": float(T1img[m].std() / T1map[m][0]),
                      "T2_mean": float(T2img[m].mean()), "T2_cv": float(T2img[m].std() / T2map[m][0])}
    # WM/GM separability from T1 alone: optimal threshold classification accuracy
    t_wm, t_gm = T1img[lab == 3], T1img[lab == 2]
    ths = np.linspace(T1w[0].item(), T1w[1].item(), 200)
    acc = max(0.5 * ((t_wm < t).mean() + (t_gm >= t).mean()) for t in ths)
    stats["WM_GM_T1_accuracy"] = float(acc)
    phantom[name] = stats
    np.savez(f"results/phantom_{name.split()[0]}_{name.split()[-1].strip('()')}.npz", T1=T1img, T2=T2img)
    print(name, json.dumps(stats), f"{time.time()-t0:.0f}s", flush=True)
out["phantom"] = phantom

# ---------------- 3. B1 robustness: true B1 = 0.9, dictionary assumes 1.0 ----------------
b1test = {}
for name, f in SCHED.items():
    D, T1v, T2v, _ = make_dictionary(f, (150, 600), (40, 250), step=0.01, TR=TR, TE=TE)
    res = {}
    for b1 in (0.9, 1.1):
        with torch.no_grad():
            clean = epg_fisp(f[None], T1w[None], T2w[None], b1=torch.full((1, 2), b1), TR=TR, TE=TE)[0]
        T1e, T2e = match(clean, D, T1v, T2v)
        res[str(b1)] = {"WM_T1_bias": (T1e[0] / T1w[0] - 1).item(), "GM_T1_bias": (T1e[1] / T1w[1] - 1).item(),
                        "WM_T2_bias": (T2e[0] / T2w[0] - 1).item(), "GM_T2_bias": (T2e[1] / T2w[1] - 1).item()}
    b1test[name] = res
    print("B1", name, json.dumps(res), flush=True)
out["b1_bias"] = b1test

json.dump(out, open(f"results/validation_N{N}.json", "w"), indent=1)
print("done")
