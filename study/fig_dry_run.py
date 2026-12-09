"""Figure of the scan-kit dry run (results/dry_run.json, results/dry_run_maps.npz -> results/fig_dry_run.png)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.load(open("results/dry_run.json"))
m = np.load("results/dry_run_maps.npz")
fig = plt.figure(figsize=(15, 8))
gs = fig.add_gridspec(2, 4, hspace=0.42, wspace=0.42)
x, y = m["x_mm"], m["y_mm"]
ext = [x[0], x[-1], y[-1], y[0]]
for i, (key, title, vmax, cmap) in enumerate((("mag", "MRF image (time-averaged)", None, "gray"),
                                              ("T1", "MRF T1 map (ms)", 1400, "magma"),
                                              ("T2", "MRF T2 map (ms)", 450, "viridis"))):
    ax = fig.add_subplot(gs[0, i])
    im = ax.imshow(m[key], extent=ext, cmap=cmap, vmin=0, vmax=vmax)
    ax.set_title(title + ", realistic case", fontsize=10)
    ax.set_xlabel("x (mm)")
    if i == 0:
        ax.set_ylabel("y (mm)")
    ax.grid(False)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
ax = fig.add_subplot(gs[0, 3])
mc = d["model_check"]
T1s = [r["T1"] for r in mc]
ax.plot(T1s, [100 * r["periodic_v05"] for r in mc], "o-", c="#c0392b", label="Z0-only periodic model (v0.5)")
ax.plot(T1s, [100 * r["segmented_v06"] for r in mc], "s-", c="#2471a3", label="with carry-over (v0.6)")
ax.set_xlabel("tube T1 (ms)")
ax.set_ylabel("difference from MRzero (%)")
ax.set_title("Fingerprint: EPG model vs MRzero", fontsize=10)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
for j, p in enumerate(("T1", "T2")):
    ax = fig.add_subplot(gs[1, 2 * j:2 * j + 2])
    for k, (lab, key, case, mk, col) in enumerate((("reference, realistic", f"{p}_ref", "realistic", "s", "#7f8c8d"),
                                                   ("MRF, realistic", f"{p}_mrf", "realistic", "o", "#c0392b"),
                                                   ("MRF, ideal", f"{p}_mrf", "ideal", "^", "#2471a3"))):
        rows = sorted(d[case], key=lambda r: r["T1_true"])
        err = [100 * (r[key] / r[f"{p}_true"] - 1) for r in rows]
        ax.plot(np.arange(len(rows)) + (k - 1) * 0.18, err, mk, c=col, ms=7, label=lab)
    rows = sorted(d["realistic"], key=lambda r: r["T1_true"])
    ax.axhline(0, c="k", lw=0.8)
    ax.set_xticks(np.arange(len(rows)), [f"{r['T1_true']:.0f}/{r['T2_true']:.0f}" for r in rows], fontsize=8)
    ax.set_xlabel("tube (true T1/T2, ms)")
    ax.set_ylabel(f"{p} error vs truth (%)")
    ax.set_title(f"{p}: references and MRF against the phantom's true values", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.suptitle("Dry run of the scan kit: .seq files simulated with MRzero, analysed with lfmrf.analysis", fontsize=12)
fig.savefig("results/fig_dry_run.png", dpi=130, bbox_inches="tight")
print("saved results/fig_dry_run.png")
