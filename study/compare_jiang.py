"""Compare the published MRF-FISP pattern of Jiang et al. 2015 with CRB-optimized designs at every field.

Run after run_jiang_matched.py. Writes results/jiang_comparison.json and results/fig_jiang.png.
All designs use the study's TE = 3 ms, TI = 10 ms and the same tissue values, so only the flip angles
(and, where stated, the TRs) differ.
"""
import json, os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lfmrf import *
torch.set_default_dtype(torch.float64)

LBL = {0.05: "50 mT", 0.10: "0.1 T", 0.55: "0.55 T", 1.5: "1.5 T", 3.0: "3 T"}
COL = {0.05: "#1b9e77", 0.10: "#66a61e", 0.55: "#7570b3", 1.5: "#e7298a", 3.0: "#d95f02"}
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})

fJ, TRJ = jiang2015_pattern()
tJ = float(TRJ.sum()) / 1000                                   # 13.1 s
summary = json.load(open("results/summary.json"))["efficiency"]
out = {"train_duration_s": tJ, "fields": {}}

with torch.no_grad():
    for B0 in FIELDS:
        T1, T2 = field_tissues(B0)
        rJ = crb(fJ, T1, T2, TR=TRJ)
        cJ = float((rJ["T1"] ** 2 + rJ["T2"] ** 2).sum())
        cJc = float(cost(fJ, T1, T2, TR=10.0))                 # Jiang flips at a constant 10 ms TR
        best = min(summary[LBL[B0]]["opt"])                     # best optimized variance x time (TR 10 ms)
        res = {"jiang_cost": cJ, "jiang_eff": cJ * tJ, "jiang_constTR_eff": cJc * 10.0, "best_opt_eff": best,
               "jiang_rel_std_sigma1": {"T1": rJ["T1"][0].tolist(), "T2": rJ["T2"][0].tolist()},
               "time_factor_vs_best": cJ * tJ / best}
        fn = f"results/jiangmatched_B{B0}.pt"
        if os.path.exists(fn):
            fM = torch.load(fn, weights_only=False)["flips"][None]
            rM = crb(fM, T1, T2, TR=TRJ)
            cM = float((rM["T1"] ** 2 + rM["T2"] ** 2).sum())
            res.update({"matched_cost": cM, "time_factor_same_length": cJ / cM,
                        "matched_rel_std_sigma1": {"T1": rM["T1"][0].tolist(), "T2": rM["T2"][0].tolist()},
                        "T1_std_ratio_WM_GM": (rJ["T1"][0] / rM["T1"][0]).tolist(),
                        "T2_std_ratio_WM_GM": (rJ["T2"][0] / rM["T2"][0]).tolist()})
        out["fields"][LBL[B0]] = res
        print(f"{LBL[B0]:7s} Jiang needs {res.get('time_factor_same_length', float('nan')):.2f}x the scan time of an "
              f"optimized train of the same length/TRs, {res['time_factor_vs_best']:.2f}x the best optimized design")

# ---------------- Monte Carlo check at 50 mT: dictionary matching, Jiang vs matched optimized ----------------
B0 = 0.05
T1, T2 = field_tissues(B0)
if os.path.exists(f"results/jiangmatched_B{B0}.pt"):
    fM = torch.load(f"results/jiangmatched_B{B0}.pt", weights_only=False)["flips"]
    with torch.no_grad():
        sigma = 0.05 / float(crb(fJ, T1, T2, TR=TRJ)["T2"][0, 0])  # noise giving 5% T2 std for Jiang in WM
    mc = {"sigma": sigma}
    gen = torch.Generator().manual_seed(0)
    for name, f in (("Jiang 2015", fJ[0]), ("Optimized, same length and TRs", fM)):
        D, T1v, T2v, _ = make_dictionary(f, (150, 600), (40, 250), step=0.01, TR=TRJ)
        with torch.no_grad():
            r = crb(f[None], T1, T2, sigma=sigma, TR=TRJ)
        row = {}
        for i, tis in enumerate(["WM", "GM"]):
            with torch.no_grad():
                clean = epg_fisp(f[None], T1[i].view(1, 1), T2[i].view(1, 1), TR=TRJ)[0]
            noise = torch.randn(500, 1000, generator=gen) + 1j * torch.randn(500, 1000, generator=gen)
            T1e, T2e = match(clean + sigma * noise, D, T1v, T2v)
            row[tis] = {"T1_std_MC": float(T1e.std() / T1[i]), "T1_std_CRB": float(r["T1"][0, i]),
                        "T2_std_MC": float(T2e.std() / T2[i]), "T2_std_CRB": float(r["T2"][0, i]),
                        "T1_bias": float(T1e.mean() / T1[i] - 1), "T2_bias": float(T2e.mean() / T2[i] - 1)}
        mc[name] = row
        print("MC", name, json.dumps(row))
    out["monte_carlo_50mT"] = mc

json.dump(out, open("results/jiang_comparison.json", "w"), indent=1)

# ---------------- Figure ----------------
fig, ax = plt.subplots(1, 3, figsize=(13, 3.4), gridspec_kw={"width_ratios": [1.1, 1.1, 1]})
labels = [LBL[b] for b in FIELDS]
same = [out["fields"][l].get("time_factor_same_length", np.nan) for l in labels]
vbest = [out["fields"][l]["time_factor_vs_best"] for l in labels]
x = np.arange(len(labels))
ax[0].bar(x - 0.2, same, 0.4, color=[COL[b] for b in FIELDS], label="vs optimized, same length and TRs")
ax[0].bar(x + 0.2, vbest, 0.4, color=[COL[b] for b in FIELDS], alpha=0.4, label="vs best optimized design")
for i in range(len(x)):
    ax[0].text(x[i] - 0.2, same[i] + 0.05, f"{same[i]:.1f}×", ha="center", fontsize=7)
    ax[0].text(x[i] + 0.2, vbest[i] + 0.05, f"{vbest[i]:.1f}×", ha="center", fontsize=7)
ax[0].axhline(1, color="k", lw=0.8)
ax[0].set_xticks(x); ax[0].set_xticklabels(labels)
ax[0].set(ylabel="scan time needed by Jiang 2015\n(relative, same precision)", title="Published design vs optimized")
ax[0].legend(fontsize=7)
for k, B0 in enumerate((0.05, 3.0)):
    a = ax[1] if k == 0 else ax[2]
    a.plot(fJ[0].numpy(), color="0.6", lw=1, label="Jiang 2015")
    fn = f"results/jiangmatched_B{B0}.pt"
    if os.path.exists(fn):
        a.plot(torch.load(fn, weights_only=False)["flips"].numpy(), color=COL[B0], lw=1.3, label=f"optimized for {LBL[B0]}")
    a.set(xlabel="TR index", ylabel="flip angle (°)", title=f"{LBL[B0]}: same 1000 pulses and TRs", ylim=(0, 92))
    a.legend(fontsize=7, loc="upper right")
plt.tight_layout(); plt.savefig("results/fig_jiang.png")
print("saved results/jiang_comparison.json and results/fig_jiang.png")
