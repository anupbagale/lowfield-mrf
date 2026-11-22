"""Analysis of the cross-field study: efficiency vs train length, transfer penalties, SAR, figures."""
import glob, json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
def logx(a, ticks=(0.25, 0.5, 1, 2, 4, 8)):
    a.set_xticks(list(ticks)); a.set_xticklabels([f"{t:g}" for t in ticks]); a.xaxis.set_minor_formatter(NullFormatter())

torch.set_num_threads(2)
from lfmrf import *
torch.set_default_dtype(torch.float64)

TR = 10.0
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
COL = {0.05: "#1b9e77", 0.10: "#66a61e", 0.55: "#7570b3", 1.5: "#e7298a", 3.0: "#d95f02"}
LBL = {0.05: "50 mT", 0.10: "0.1 T", 0.55: "0.55 T", 1.5: "1.5 T", 3.0: "3 T"}

opt = {}
for fn in glob.glob("results/opt_B*_N*.pt"):
    d = torch.load(fn, weights_only=False)
    opt[(d["B0"], d["N"])] = d["flips"]
Ns = sorted({n for _, n in opt})
fields = [b for b in FIELDS if any((b, n) in opt for n in Ns)]

def cost(flips, B0):
    """Sum over WM/GM of relative CRB variances (sigma = 1). Equals required scan time per unit precision / time."""
    T1, T2 = field_tissues(B0)
    with torch.no_grad():
        r = crb(flips.reshape(1, -1), T1, T2, TR=TR)
    return float((r["T1"] ** 2 + r["T2"] ** 2).sum()), {k: v[0].numpy() for k, v in r.items()}

summary = {"efficiency": {}, "transfer": {}, "per_param": {}}

# ---------------- Efficiency vs train duration ----------------
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for B0 in fields:
    ns = [n for n in Ns if (B0, n) in opt]
    t = np.array(ns) * TR / 1000
    e_opt = np.array([cost(opt[(B0, n)], B0)[0] for n in ns]) * t
    e_ref = np.array([cost(sinusoidal_schedule(n)[0], B0)[0] for n in ns]) * t
    summary["efficiency"][LBL[B0]] = {"N": ns, "opt": e_opt.tolist(), "ref": e_ref.tolist()}
    ax[0].plot(t, e_opt, "o-", color=COL[B0], label=LBL[B0], ms=3)
    ax[0].plot(t, e_ref, "x--", color=COL[B0], alpha=0.5, ms=3)
    ib = int(np.argmin(e_opt))
    ax[1].bar(LBL[B0], t[ib], color=COL[B0])
ax[0].set(xscale="log", yscale="log", xlabel="train duration (s)",
          ylabel="variance × time (lower = better)", title="Encoding efficiency (solid: optimized, dashed: sinusoidal)")
ax[0].legend(fontsize=7)
ax[1].set(ylabel="most efficient train duration (s)", title="Optimal train length")
logx(ax[0]); plt.tight_layout(); plt.savefig("results/fig_efficiency.png"); plt.close()

# ---------------- Transfer matrix: schedule designed at field i, used at field j ----------------
for N in [n for n in (100, 200) if all((b, n) in opt for b in fields)]:
    M = np.zeros((len(fields), len(fields)))
    for i, Bi in enumerate(fields):
        for j, Bj in enumerate(fields):
            M[i, j] = cost(opt[(Bi, N)], Bj)[0] / cost(opt[(Bj, N)], Bj)[0]
    summary["transfer"][N] = {"fields": [LBL[b] for b in fields], "matrix": M.tolist()}
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(M, cmap="magma_r", vmin=1, vmax=max(2.0, M.max()))
    for i in range(len(fields)):
        for j in range(len(fields)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] > 1.6 else "black")
    ax.set_xticks(range(len(fields))); ax.set_xticklabels([LBL[b] for b in fields])
    ax.set_yticks(range(len(fields))); ax.set_yticklabels([LBL[b] for b in fields])
    ax.set(xlabel="field where the sequence is used", ylabel="field the sequence was optimized for",
           title=f"Scan-time penalty (N = {N})"); ax.grid(False)
    plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout(); plt.savefig(f"results/fig_transfer_N{N}.png"); plt.close()

# ---------------- Schedules and per-parameter precision at N = 200 ----------------
N = 200
if all((b, N) in opt for b in fields):
    fig, ax = plt.subplots(len(fields), 1, figsize=(6, 1.3 * len(fields)), sharex=True)
    for k, B0 in enumerate(fields):
        ax[k].plot(opt[(B0, N)].numpy(), color=COL[B0], lw=1.5)
        ax[k].set_ylim(0, 92); ax[k].set_ylabel(f"{LBL[B0]}\nα (°)", fontsize=8)
        c, r = cost(opt[(B0, N)], B0)
        summary["per_param"][LBL[B0]] = {"cost": c, **{k2: v.tolist() for k2, v in r.items()}}
    ax[-1].set_xlabel("TR index"); ax[0].set_title("CRB-optimized flip-angle trains (N = 200, TR = 10 ms)")
    plt.tight_layout(); plt.savefig("results/fig_schedules.png"); plt.close()

json.dump(summary, open("results/summary.json", "w"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != "per_param"}, indent=1)[:4000])
print(json.dumps(summary["per_param"], indent=1))
