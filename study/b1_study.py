"""B1 (transmit-field) study at 50 mT and 3 T.

1. Bias: the true flip angles are scaled by B1 (0.8-1.2) but the model assumes B1 = 1.
2. Precision: CRB of T1/T2 when B1 is estimated too, the B1 precision itself, and B1-aware designs
   (run_b1_opt.py).
3. Monte Carlo at 50 mT: matching against a B1 dictionary (B1 0.7-1.3) with true B1 = 0.9.
4. B1 and the slice profile together: both must be modelled.
Writes results/b1.json and results/fig_b1.png.
"""
import json, os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lfmrf import *
torch.set_default_dtype(torch.float64)

TE = 3.0
B1_TRUE = [0.8, 0.9, 1.0, 1.1, 1.2]
LBL = {0.05: "50 mT", 3.0: "3 T"}


def load(fn):
    return torch.load(fn, weights_only=False)["flips"] if os.path.exists(fn) else None


def coarse(signal, flips, TR):
    D, T1v, T2v, _ = make_dictionary(flips, (80, 4000), (15, 600), step=0.04, TR=TR, TE=TE)
    return tuple(float(x) for x in match(signal[None], D, T1v, T2v))


fJ, TRJ = jiang2015_pattern()
designs = {
    0.05: {"Optimized for 50 mT": (load("results/opt_B0.05_N100.pt"), 10.0),
           "Optimized for 50 mT, B1-aware": (load("results/b1opt_B0.05_N100.pt"), 10.0),
           "Optimized for 3 T": (load("results/opt_B3.0_N100.pt"), 10.0),
           "Jiang 2015": (fJ[0], TRJ)},
    3.0: {"Optimized for 3 T": (load("results/opt_B3.0_N100.pt"), 10.0),
          "Optimized for 3 T, B1-aware": (load("results/b1opt_B3.0_N100.pt"), 10.0),
          "Jiang 2015": (fJ[0], TRJ)},
}
out = {"B1_true": B1_TRUE, "fields": {}}

# ---------------- 1-2. Bias without a B1 dimension; precision with B1 estimated ----------------
for B0, dd in designs.items():
    T1, T2 = field_tissues(B0)
    res = {}
    for name, (f, TR) in dd.items():
        if f is None:
            continue
        row = {"bias": {}}
        for b1 in B1_TRUE:
            row["bias"][str(b1)] = {}
            for i, tis in enumerate(["WM", "GM"]):
                with torch.no_grad():
                    sig = epg_fisp(f[None], T1[i].view(1, 1), T2[i].view(1, 1), b1=torch.tensor([[b1]]), TR=TR, TE=TE)[0, 0]
                t1, t2 = refine(sig, f, *coarse(sig, f, TR), TR=TR, TE=TE)
                row["bias"][str(b1)][tis] = {"T1": t1 / float(T1[i]) - 1, "T2": t2 / float(T2[i]) - 1}
        with torch.no_grad():
            r0 = crb(f[None], T1, T2, TR=TR, TE=TE)
            r1 = crb(f[None], T1, T2, TR=TR, TE=TE, with_b1=True)
        c0 = float((r0["T1"] ** 2 + r0["T2"] ** 2).sum()); c1 = float((r1["T1"] ** 2 + r1["T2"] ** 2).sum())
        row.update({"cost_B1_known": c0, "cost_B1_estimated": c1, "precision_cost_of_estimating_B1": c1 / c0,
                    "B1_std_sigma1": r1["B1"][0].tolist()})
        res[name] = row
        b = row["bias"]
        print(f"{LBL[B0]:5s} {name:32s} B1=0.9: WM T1 {100*b['0.9']['WM']['T1']:+5.1f}% T2 {100*b['0.9']['WM']['T2']:+5.1f}% | "
              f"B1=1.1: WM T1 {100*b['1.1']['WM']['T1']:+5.1f}% T2 {100*b['1.1']['WM']['T2']:+5.1f}% | "
              f"estimating B1 costs x{c1 / c0:.2f}", flush=True)
    aw = [n for n in res if "B1-aware" in n]
    if aw:
        base = "Optimized for 50 mT" if B0 == 0.05 else "Optimized for 3 T"
        res["design_gain_from_B1_aware_optimization"] = res[base]["cost_B1_estimated"] / res[aw[0]]["cost_B1_estimated"]
        print(f"{LBL[B0]}: B1-aware design saves x{res['design_gain_from_B1_aware_optimization']:.2f} in scan time when B1 is estimated")
    out["fields"][LBL[B0]] = res

# ---------------- 3. Monte Carlo with a B1 dictionary at 50 mT ----------------
B0 = 0.05
T1, T2 = field_tissues(B0)
SIGMA, B1_MC = 0.04, 0.9
mc = {"sigma": SIGMA, "B1_true": B1_MC}
gen = torch.Generator().manual_seed(0)
for name in ("Optimized for 50 mT", "Optimized for 50 mT, B1-aware", "Optimized for 3 T"):
    f, TR = designs[B0][name]
    if f is None:
        continue
    D, T1v, T2v, B1v = b1_dictionary(f, b1_range=(0.7, 1.3), b1_step=0.02, T1_range=(150, 600), T2_range=(40, 250),
                                     step=0.02, TR=TR, TE=TE)
    D1, T1u, T2u, _ = make_dictionary(f, (150, 600), (40, 250), step=0.02, TR=TR, TE=TE)       # B1 = 1 only
    with torch.no_grad():
        r = crb(f[None], T1, T2, sigma=SIGMA, with_b1=True, TR=TR, TE=TE)
    row = {}
    for i, tis in enumerate(["WM", "GM"]):
        with torch.no_grad():
            clean = epg_fisp(f[None], T1[i].view(1, 1), T2[i].view(1, 1), b1=torch.tensor([[B1_MC]]), TR=TR, TE=TE)[0]
        noisy = clean + SIGMA * (torch.randn(500, f.numel(), generator=gen) + 1j * torch.randn(500, f.numel(), generator=gen))
        T1e, T2e, B1e = match(noisy, D, T1v, T2v, B1v)
        T1n, T2n = match(noisy, D1, T1u, T2u)
        row[tis] = {"with_B1": {"T1_bias": float(T1e.mean() / T1[i] - 1), "T2_bias": float(T2e.mean() / T2[i] - 1),
                                "B1_mean": float(B1e.mean()), "T1_std": float(T1e.std() / T1[i]), "T2_std": float(T2e.std() / T2[i]),
                                "B1_std": float(B1e.std()), "T1_std_CRB": float(r["T1"][0, i]), "T2_std_CRB": float(r["T2"][0, i]),
                                "B1_std_CRB": float(r["B1"][0, i])},
                    "without_B1": {"T1_bias": float(T1n.mean() / T1[i] - 1), "T2_bias": float(T2n.mean() / T2[i] - 1),
                                   "T1_std": float(T1n.std() / T1[i]), "T2_std": float(T2n.std() / T2[i])}}
    mc[name] = row
    w = row["WM"]
    print(f"MC {name:32s} WM with B1 dim: T1 bias {100*w['with_B1']['T1_bias']:+.1f}% std {100*w['with_B1']['T1_std']:.1f}% (CRB {100*w['with_B1']['T1_std_CRB']:.1f}%), "
          f"T2 bias {100*w['with_B1']['T2_bias']:+.1f}% std {100*w['with_B1']['T2_std']:.1f}% (CRB {100*w['with_B1']['T2_std_CRB']:.1f}%), "
          f"B1 {w['with_B1']['B1_mean']:.3f} +/- {w['with_B1']['B1_std']:.3f} (CRB {w['with_B1']['B1_std_CRB']:.3f}) | "
          f"without: T1 bias {100*w['without_B1']['T1_bias']:+.1f}% T2 bias {100*w['without_B1']['T2_bias']:+.1f}%", flush=True)
out["monte_carlo_50mT"] = mc

# ---------------- 4. B1 and slice profile together (noise-free, WM at 50 mT) ----------------
P = sinc_slice_profile()
f, TR = designs[0.05]["Optimized for 50 mT"]
with torch.no_grad():
    truth = apply_profile(epg_fisp, P, f[None], T1[0].view(1, 1), T2[0].view(1, 1), b1=torch.tensor([[0.9]]), TR=TR, TE=TE)[0, 0]
start = coarse(truth, f, TR)
combo = {}
for label, kwargs in (("neither", dict()), ("B1 only", dict(B1=1.0)), ("slice profile only", dict(profile=P)),
                      ("B1 and slice profile", dict(B1=1.0, profile=P))):
    est = refine(truth, f, *start, TR=TR, TE=TE, **kwargs)
    combo[label] = {"T1": est[0] / float(T1[0]) - 1, "T2": est[1] / float(T2[0]) - 1, **({"B1": est[2]} if len(est) == 3 else {})}
    print(f"combined truth (profile, B1=0.9), model with {label:22s}: T1 {100*combo[label]['T1']:+6.2f}%  T2 {100*combo[label]['T2']:+6.2f}%"
          + (f"  B1 {combo[label]['B1']:.4f}" if "B1" in combo[label] else ""), flush=True)
out["profile_and_B1_WM_50mT"] = combo
json.dump(out, open("results/b1.json", "w"), indent=1)

# ---------------- Figure ----------------
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(13, 3.5))
col = {"Optimized for 50 mT": "#1b9e77", "Optimized for 50 mT, B1-aware": "#66c2a5", "Optimized for 3 T": "#d95f02", "Jiang 2015": "0.4"}
r50 = out["fields"]["50 mT"]
for k, par in enumerate(("T1", "T2")):
    for name, row in r50.items():
        if not isinstance(row, dict) or "bias" not in row:
            continue
        ax[k].plot(B1_TRUE, [100 * row["bias"][str(b)]["WM"][par] for b in B1_TRUE], "o-", color=col[name], label=name, ms=3)
    ax[k].axhline(0, color="k", lw=0.8)
    ax[k].set(xlabel="true B1 (flip-angle scale)", ylabel=f"WM {par} bias (%)", title=f"50 mT: {par} bias if B1 is ignored")
ax[0].legend(fontsize=7)
labels = list(combo)
x = np.arange(len(labels))
ax[2].bar(x - 0.2, [100 * combo[l]["T1"] for l in labels], 0.4, color="#2a6fbb", label="T1")
ax[2].bar(x + 0.2, [100 * combo[l]["T2"] for l in labels], 0.4, color="#c2571a", label="T2")
ax[2].axhline(0, color="k", lw=0.8)
ax[2].set_xticks(x); ax[2].set_xticklabels([l.replace(" and ", " +\n").replace(" only", "\nonly") for l in labels], fontsize=7)
ax[2].set(ylabel="WM error (%)", title="Real data has both: which model removes the error?")
ax[2].legend(fontsize=7)
plt.tight_layout(); plt.savefig("results/fig_b1.png")
print("saved")
