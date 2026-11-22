"""Second analysis: constraints (flip-angle cap, SAR), segmented acquisitions, validation figures."""
import glob, json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
torch.set_num_threads(1)
from lfmrf import *
torch.set_default_dtype(torch.float64)
from analyze import COL, LBL, cost, opt, TR

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
out = {}

# ---------------- Constraints: flip-angle cap and RF power (SAR) ----------------
def ex(name):
    return torch.load(f"results/extra_{name}.pt", weights_only=False)["flips"]
rows = [
    ("50 mT", 0.05, "max 90° (reference)", opt[(0.05, 200)]),
    ("50 mT", 0.05, "max 180°", ex("amax180_0.05")),
    ("50 mT", 0.05, "max 60°", ex("amax60_0.05")),
    ("50 mT", 0.05, "3 T-like SAR cap (RMS ≤ 40°)", ex("lowcap_0.05")),
    ("3 T", 3.0, "max 90° (reference)", opt[(3.0, 200)]),
    ("3 T", 3.0, "max 180°, no SAR limit", ex("amax180_3T")),
    ("3 T", 3.0, "SAR cap (RMS ≤ 40°)", ex("sar3T_capped")),
    ("3 T", 3.0, "max 180° + SAR cap", ex("amax180_3T_capped")),
]
cons = []
for fld, B0, label, f in rows:
    c, _ = cost(f, B0)
    ref = cost(opt[(B0, 200)], B0)[0]
    cons.append({"field": fld, "constraint": label, "cost": c, "time_ratio_vs_ref": c / ref,
                 "rms_flip": float(torch.sqrt((f ** 2).mean())), "max_flip": float(f.max())})
out["constraints"] = cons
for r in cons:
    print(f"{r['field']:6s} {r['constraint']:32s} time x{r['time_ratio_vs_ref']:.2f}  rms {r['rms_flip']:.0f}°  max {r['max_flip']:.0f}°")

# B1 as an extra unknown
f_b1 = ex("b1aware_0.05")
T1, T2 = field_tissues(0.05)
with torch.no_grad():
    r_std = crb(opt[(0.05, 200)][None], T1, T2, with_b1=True)
    r_aw = crb(f_b1[None], T1, T2, with_b1=True)
c_std = float((r_std["T1"] ** 2 + r_std["T2"] ** 2).sum()); c_aw = float((r_aw["T1"] ** 2 + r_aw["T2"] ** 2).sum())
c_nob1 = cost(opt[(0.05, 200)], 0.05)[0]
out["b1_unknown"] = {"cost_known_B1": c_nob1, "cost_B1_unknown_standard_design": c_std,
                     "cost_B1_unknown_B1aware_design": c_aw}
print("B1 unknown:", out["b1_unknown"])

fig, ax = plt.subplots(1, 2, figsize=(9, 2.8), sharey=True)
for k, (B0, names) in enumerate([(0.05, [("max 90°", opt[(0.05, 200)]), ("max 180°", ex("amax180_0.05"))]),
                                 (3.0, [("max 90°", opt[(3.0, 200)]), ("SAR cap RMS ≤ 40°", ex("sar3T_capped"))])]):
    for j, (nm, f) in enumerate(names):
        ax[k].plot(f.numpy(), lw=1.5, color=COL[B0], alpha=1.0 if j == 0 else 0.5, ls="-" if j == 0 else "--", label=nm)
    ax[k].set(title=f"{LBL[B0]}", xlabel="TR index"); ax[k].legend(fontsize=7)
ax[0].set_ylabel("flip angle (°)")
plt.tight_layout(); plt.savefig("results/fig_constraints.png"); plt.close()

# ---------------- Segmented (repeated) acquisitions ----------------
seg = {}
for fn in sorted(glob.glob("results/per_B*_N*.pt")):
    d = torch.load(fn, weights_only=False)
    B0, N = d["B0"], d["N"]
    seg.setdefault(LBL[B0], {})[N] = {"eff": float(d["info"]["loss_starts"].min()), "Trec_ms": d["trec"],
                                      "segment_s": (10 + N * TR + d["trec"]) / 1000}
out["segmented"] = seg
print(json.dumps(seg, indent=1))
if seg:
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for B0 in FIELDS:
        if LBL[B0] not in seg:
            continue
        ns = sorted(seg[LBL[B0]])
        ax[0].plot([n * TR / 1000 for n in ns], [seg[LBL[B0]][n]["eff"] for n in ns], "o-", color=COL[B0], label=LBL[B0], ms=3)
        best = min(ns, key=lambda n: seg[LBL[B0]][n]["eff"])
        b = seg[LBL[B0]][best]
        ax[1].bar(LBL[B0], best * TR / 1000, color=COL[B0], alpha=0.9)
        ax[1].bar(LBL[B0], b["Trec_ms"] / 1000, bottom=best * TR / 1000, color=COL[B0], alpha=0.35)
    ax[0].set(xscale="log", yscale="log", xlabel="train duration (s)", ylabel="variance × total time",
              title="Repeated trains with optimized recovery")
    ax[0].legend(fontsize=7)
    ax[1].set(ylabel="segment duration (s)", title="Best segment: train (dark) + recovery (light)")
    plt.tight_layout(); plt.savefig("results/fig_segmented_joint_only.png"); plt.close()

# ---------------- Validation figures ----------------
for vfile in sorted(glob.glob("results/validation_N*.json")):
    v = json.load(open(vfile)); N = v["N"]
    names = list(v["monte_carlo"])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    for k, par in enumerate(["T1", "T2"]):
        x = np.arange(len(names)); w = 0.2
        for j, tis in enumerate(["WM", "GM"]):
            ax[k].bar(x + (2 * j - 1.5) * w, [100 * v["monte_carlo"][n][tis][f"{par}_std_rel_CRB"] for n in names], w,
                      label=f"{tis} CRB", color=["#2a6fbb", "#c2571a"][j])
            ax[k].bar(x + (2 * j - 0.5) * w, [100 * v["monte_carlo"][n][tis][f"{par}_std_rel_MC"] for n in names], w,
                      label=f"{tis} Monte Carlo", color=["#9cc3ea", "#f0b48c"][j])
        ax[k].set_xticks(x); ax[k].set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=7)
        ax[k].set(ylabel="relative std (%)", title=f"{par} precision at 50 mT (N = {N}, σ = {v['sigma']})")
    ax[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f"results/fig_mc_N{N}.png"); plt.close()

    truth = np.load("results/phantom_truth.npz")
    files = [("Optimized for 50 mT", "Optimized_mT"), ("Optimized for 3 T", "Optimized_T"),
             ("Sinusoidal (MRF-FISP-like)", "Sinusoidal_MRF-FISP-like")]
    fig, ax = plt.subplots(2, 4, figsize=(10, 5.2))
    for r, (par, vmax, cmap) in enumerate([("T1", 450, "viridis"), ("T2", 160, "magma")]):
        tr = truth[par].copy(); tr[truth["lab"] == 0] = np.nan
        ax[r, 0].imshow(tr, vmin=0, vmax=vmax, cmap=cmap); ax[r, 0].set_title(f"true {par}", fontsize=8)
        for c, (nm, fn) in enumerate(files):
            try:
                img = np.load(f"results/phantom_{fn}.npz")[par].copy()
            except FileNotFoundError:
                continue
            img[truth["lab"] == 0] = np.nan
            im = ax[r, c + 1].imshow(img, vmin=0, vmax=vmax, cmap=cmap)
            st = v["phantom"][nm]
            sub = f"WM/GM CV {100*st['WM'][par+'_cv']:.1f}/{100*st['GM'][par+'_cv']:.1f}%"
            ax[r, c + 1].set_title(f"{nm}\n{sub}", fontsize=7)
        plt.colorbar(im, ax=ax[r, :], fraction=0.015, label=f"{par} (ms)")
    for a in ax.flat:
        a.axis("off")
    fig.suptitle(f"Digital brain phantom at 50 mT, same scan time (N = {N}, TR = 10 ms, σ = {v['sigma']})", fontsize=9)
    plt.savefig(f"results/fig_phantom_N{N}.png", bbox_inches="tight"); plt.close()
    out[f"validation_N{N}"] = v

json.dump(out, open("results/summary2.json", "w"), indent=1, default=float)
print("saved")
