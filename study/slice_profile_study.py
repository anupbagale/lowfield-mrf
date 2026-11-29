"""Slice-profile study at 50 mT and 3 T.

1. Bias: the measured signal is slice-integrated (sinc pulse of the Pulseq protocol, 8 mm), but the
   estimation model assumes the nominal flip angle everywhere. Noise-free fits show the systematic error.
2. Consistency: fitting with the slice-profile model recovers the truth.
3. Precision: CRB cost with the profile vs an ideal (rectangular) slice, and the gain from designing the
   train with the profile in the loop (run_profile_opt.py).

Fits are a coarse dictionary match, a grid walk until the optimum is enclosed, and two rounds of local
refinement (to 0.05%), which behaves like a noise-free least-squares fit. Writes results/slice_profile.json and fig_slice_profile.png.
"""
import json, os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lfmrf import *
torch.set_default_dtype(torch.float64)

P = sinc_slice_profile()
TE = 3.0


def sim(flips, T1, T2, TR, profile):
    flips = torch.as_tensor(flips, dtype=torch.float64).reshape(1, -1)
    T1 = torch.as_tensor(T1, dtype=torch.float64).reshape(1, -1); T2 = torch.as_tensor(T2, dtype=torch.float64).reshape(1, -1)
    with torch.no_grad():
        if profile is None:
            return epg_fisp(flips, T1, T2, TR=TR, TE=TE)[0]
        return apply_profile(epg_fisp, profile, flips, T1, T2, TR=TR, TE=TE)[0]


def _best_on_grid(signal, flips, TR, profile, t1, t2, half, step):
    g1 = t1 * np.exp(np.arange(-half, half + step / 2, step)); g2 = t2 * np.exp(np.arange(-half, half + step / 2, step))
    G1, G2 = np.meshgrid(g1, g2, indexing="ij")
    g1v, g2v = G1.ravel(), G2.ravel()
    chunk = 4000 if profile is None else max(1, 4000 // len(profile.weights))   # bound memory
    A = torch.cat([sim(flips, g1v[i:i + chunk], g2v[i:i + chunk], TR, profile) for i in range(0, len(g1v), chunk)])
    A = A / torch.linalg.norm(A, dim=1, keepdim=True)
    k = int(torch.argmax(torch.abs(A @ torch.conj(signal))))
    i, j = np.unravel_index(k, G1.shape)
    on_edge = i in (0, G1.shape[0] - 1) or j in (0, G1.shape[1] - 1)
    return float(G1[i, j]), float(G2[i, j]), on_edge


def fit(signal, flips, TR, profile, start=None):
    """Noise-free (T1, T2) estimate under a given model.

    Start from a coarse nominal-flip dictionary match (or ``start``), walk a +/-10% grid (2% steps) until
    the best point is inside the window, then refine to 0.2% and 0.05% steps."""
    if start is None:
        D, T1v, T2v, _ = make_dictionary(flips, (80, 4000), (15, 600), step=0.04, TR=TR, TE=TE)
        start = tuple(float(x) for x in match(signal[None], D, T1v, T2v))
    t1, t2 = start
    for _ in range(40):
        t1, t2, edge = _best_on_grid(signal, flips, TR, profile, t1, t2, 0.10, 0.02)
        if not edge:
            break
    else:
        raise RuntimeError("grid walk did not converge")
    t1, t2, _ = _best_on_grid(signal, flips, TR, profile, t1, t2, 0.02, 0.002)
    t1, t2, _ = _best_on_grid(signal, flips, TR, profile, t1, t2, 0.003, 0.0005)
    return t1, t2


def load(fn):
    return torch.load(fn, weights_only=False)["flips"] if os.path.exists(fn) else None


fJ, TRJ = jiang2015_pattern()
designs = {
    0.05: {"Optimized for 50 mT": (load("results/opt_B0.05_N100.pt"), 10.0),
           "Optimized for 50 mT with slice profile": (load("results/profileopt_B0.05_N100.pt"), 10.0),
           "Optimized for 3 T": (load("results/opt_B3.0_N100.pt"), 10.0),
           "Jiang 2015": (fJ[0], TRJ)},
    3.0: {"Optimized for 3 T": (load("results/opt_B3.0_N100.pt"), 10.0),
          "Optimized for 3 T with slice profile": (load("results/profileopt_B3.0_N100.pt"), 10.0),
          "Jiang 2015": (fJ[0], TRJ)},
}
LBL = {0.05: "50 mT", 3.0: "3 T"}
out = {"profile": {"duration_ms": 1.6, "time_bandwidth": 4, "apodization": 0.5, "thickness_mm": 8.0,
                   "positions": int(len(P.z))}, "fields": {}}

for B0, dd in designs.items():
    T1, T2 = field_tissues(B0)
    res = {}
    for name, (f, TR) in dd.items():
        if f is None:
            continue
        row = {"bias": {}, "consistency": {}}
        for i, tis in enumerate(["WM", "GM"]):
            truth = sim(f, T1[i], T2[i], TR, P)[0]
            t1, t2 = fit(truth, f, TR, None)
            row["bias"][tis] = {"T1": t1 / float(T1[i]) - 1, "T2": t2 / float(T2[i]) - 1}
            t1, t2 = fit(truth, f, TR, P, start=(t1, t2))      # the profile model starts from the biased estimate
            row["consistency"][tis] = {"T1": t1 / float(T1[i]) - 1, "T2": t2 / float(T2[i]) - 1}
        with torch.no_grad():
            c_ideal = float(cost(f[None], T1, T2, TR=TR, TE=TE))
            c_prof = float(cost(f[None], T1, T2, TR=TR, TE=TE, profile=P))
        row["cost_ideal_slice"], row["cost_with_profile"] = c_ideal, c_prof
        row["precision_cost_of_profile"] = c_prof / c_ideal
        res[name] = row
        b = row["bias"]
        print(f"{LBL[B0]:5s} {name:40s} bias WM T1 {100*b['WM']['T1']:+5.1f}% T2 {100*b['WM']['T2']:+5.1f}%  "
              f"GM T1 {100*b['GM']['T1']:+5.1f}% T2 {100*b['GM']['T2']:+5.1f}%   profile costs x{c_prof / c_ideal:.2f} in scan time", flush=True)
    # design gain: profile-optimized vs ideal-optimized, both evaluated with the profile
    a = [n for n in res if "with slice profile" in n]
    if a:
        base = "Optimized for 50 mT" if B0 == 0.05 else "Optimized for 3 T"
        res["design_gain_from_profile_aware_optimization"] = res[base]["cost_with_profile"] / res[a[0]]["cost_with_profile"]
        print(f"{LBL[B0]}: designing with the profile saves x{res['design_gain_from_profile_aware_optimization']:.2f} in scan time")
    out["fields"][LBL[B0]] = res

json.dump(out, open("results/slice_profile.json", "w"), indent=1)

# ---------------- Figure ----------------
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(13, 3.5), gridspec_kw={"width_ratios": [1, 1.25, 1.25]})
zz = np.concatenate([-P.z[::-1], P.z]) * 1e3
for a, col in zip((10, 45, 90), ("#9cc3ea", "#2a6fbb", "#08306b")):
    ia = int(np.argmin(abs(P.alpha_grid - a)))
    eff = P.ratio[ia] * P.alpha_grid[ia]
    ax[0].plot(zz, np.concatenate([eff[::-1], eff]), color=col, label=f"nominal {a}°")
ax[0].axvspan(-4, 4, color="0.9", zorder=0)
ax[0].set(xlabel="position across slice (mm)", ylabel="effective flip angle (°)", title="Sinc pulse slice profile (8 mm)")
ax[0].legend(fontsize=7)
for k, B0 in enumerate((0.05, 3.0)):
    r = out["fields"][LBL[B0]]
    names = [n for n in r if isinstance(r[n], dict) and "bias" in r[n]]
    x = np.arange(len(names)); w = 0.2
    for j, (tis, par, c) in enumerate([("WM", "T1", "#2a6fbb"), ("GM", "T1", "#9cc3ea"), ("WM", "T2", "#c2571a"), ("GM", "T2", "#f0b48c")]):
        ax[k + 1].bar(x + (j - 1.5) * w, [100 * r[n]["bias"][tis][par] for n in names], w, color=c, label=f"{tis} {par}")
    ax[k + 1].axhline(0, color="k", lw=0.8)
    ax[k + 1].set_xticks(x); ax[k + 1].set_xticklabels([n.replace("Optimized", "Opt.").replace(" with slice profile", "\n+ profile") for n in names], fontsize=7)
    ax[k + 1].set(ylabel="bias if profile ignored (%)", title=f"{LBL[B0]}: T1/T2 bias from ignoring the slice profile")
    ax[k + 1].legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.savefig("results/fig_slice_profile.png")
print("saved")
