"""From matched-SNR design results to realistic scan times and voxel sizes across field strengths.

Uses the design efficiencies already computed (single shot, segmented, and 100-pulse trains with the
sinc slice profile) and the SNR-vs-field model of lfmrf.snr, for several crossover fields and a
B0^1.5 power law. Everything is relative to 3 T. Writes results/snr.json and results/fig_snr.png.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lfmrf import *

LBL = {0.05: "50 mT", 0.10: "0.1 T", 0.55: "0.55 T", 1.5: "1.5 T", 3.0: "3 T"}
COL = {0.05: "#1b9e77", 0.10: "#66a61e", 0.55: "#7570b3", 1.5: "#e7298a", 3.0: "#d95f02"}
MODELS = {"coil+body noise, Bc = 0.1 T": dict(model="noise", B_cross=0.1),
          "coil+body noise, Bc = 0.3 T": dict(model="noise", B_cross=0.3),
          "coil+body noise, Bc = 1 T": dict(model="noise", B_cross=1.0),
          "power law B0^1.5": dict(model="power", exponent=1.5)}

single = {b: min(json.load(open("results/summary.json"))["efficiency"][LBL[b]]["opt"]) for b in FIELDS}
seg = {b: json.load(open("results/segmented_best.json"))[LBL[b]]["eff"] for b in FIELDS}
sp = json.load(open("results/slice_profile.json"))["fields"]
prof = {0.05: min(sp["50 mT"][n]["cost_with_profile"] for n in ("Optimized for 50 mT", "Optimized for 50 mT with slice profile")),
        3.0: min(sp["3 T"][n]["cost_with_profile"] for n in ("Optimized for 3 T", "Optimized for 3 T with slice profile"))}

out = {"models": {k: v for k, v in MODELS.items()}, "fields": {}}
for b in FIELDS:
    row = {"design_gain_vs_3T": {"single_shot": single[3.0] / single[b], "segmented": seg[3.0] / seg[b]}}
    if b in prof:
        row["design_gain_vs_3T"]["slice_profile_N100"] = prof[3.0] / prof[b]
    for name, kw in MODELS.items():
        snr = float(relative_snr(b, **kw))
        t_int = 1.0 / snr ** 2
        t_seg = float(scan_time_factor(b, seg[b], seg[3.0], **kw))
        row[name] = {"snr_vs_3T": snr, "local_exponent": local_exponent(b, **kw),
                     "time_factor_intrinsic": t_int, "time_factor_segmented_design": t_seg,
                     "voxel_edge_equal_time_intrinsic": float(voxel_edge_factor(t_int)),
                     "voxel_edge_equal_time_segmented": float(voxel_edge_factor(t_seg))}
        if b in prof:
            row[name]["time_factor_slice_profile_N100"] = float(scan_time_factor(b, prof[b], prof[3.0], **kw))
    out["fields"][LBL[b]] = row

g = seg[3.0] / seg[0.05]
out["relaxation_gain_50mT_segmented"] = g
out["equivalent_field_of_gain_T"] = {name: equivalent_field(0.05, g, **kw) for name, kw in MODELS.items()}
json.dump(out, open("results/snr.json", "w"), indent=1)

r50 = out["fields"]["50 mT"]
for name in MODELS:
    m = r50[name]
    print(f"{name:30s} SNR(50 mT)/SNR(3 T) = 1/{1/m['snr_vs_3T']:6.0f}   time x{m['time_factor_intrinsic']:9.0f} (SNR only) -> "
          f"x{m['time_factor_segmented_design']:8.0f} (with design gain)   voxel edge x{m['voxel_edge_equal_time_intrinsic']:.2f} -> "
          f"x{m['voxel_edge_equal_time_segmented']:.2f}   gain worth going to {1000*out['equivalent_field_of_gain_T'][name]:.0f} mT")

# ---------------- Figure ----------------
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
bb = np.geomspace(0.02, 4, 200)
for (name, kw), ls in zip(MODELS.items(), ("-", "-", "-", "--")):
    alpha = {"Bc = 0.1 T": 0.45, "Bc = 0.3 T": 1.0, "Bc = 1 T": 0.45}.get(name.split(", ")[-1], 0.8)
    ax[0].loglog(bb, relative_snr(bb, **kw), ls, color="0.2", alpha=alpha, label=name)
for b in FIELDS:
    ax[0].plot(b, relative_snr(b, **MODELS["coil+body noise, Bc = 0.3 T"]), "o", color=COL[b], ms=5)
ax[0].set(xlabel="B0 (T)", ylabel="SNR relative to 3 T", title="SNR vs field (same voxel and coil geometry)")
ax[0].legend(fontsize=6)

names = list(MODELS)
x = np.arange(len(FIELDS) - 1)
low = [b for b in FIELDS if b != 3.0]
for k, key, lab in ((0, "time_factor_intrinsic", "SNR only"), (1, "time_factor_segmented_design", "SNR + design efficiency")):
    vals = np.array([[out["fields"][LBL[b]][n][key] for n in names] for b in low])
    mid = vals[:, 1]
    ax[1].bar(x + (k - 0.5) * 0.38, mid, 0.38, color=[COL[b] for b in low], alpha=0.35 if k == 0 else 1.0,
              yerr=[mid - vals.min(1), vals.max(1) - mid], capsize=2, label=lab, ecolor="0.3")
ax[1].set_yscale("log"); ax[1].set_xticks(x); ax[1].set_xticklabels([LBL[b] for b in low])
ax[1].set(ylabel="scan time relative to 3 T", title="Same voxel, same T1/T2 precision")
ax[1].legend(fontsize=7)
for k, key, lab in ((0, "voxel_edge_equal_time_intrinsic", "SNR only"), (1, "voxel_edge_equal_time_segmented", "SNR + design efficiency")):
    vals = np.array([[out["fields"][LBL[b]][n][key] for n in names] for b in low])
    mid = vals[:, 1]
    ax[2].bar(x + (k - 0.5) * 0.38, mid, 0.38, color=[COL[b] for b in low], alpha=0.35 if k == 0 else 1.0,
              yerr=[mid - vals.min(1), vals.max(1) - mid], capsize=2, label=lab, ecolor="0.3")
ax[2].set_xticks(x); ax[2].set_xticklabels([LBL[b] for b in low])
ax[2].set(ylabel="voxel edge relative to 3 T", title="Same scan time and precision: voxel size")
ax[2].legend(fontsize=7)
plt.tight_layout(); plt.savefig("results/fig_snr.png")
print("saved")
