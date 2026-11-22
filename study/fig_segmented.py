import glob, json, numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
def logx(a, ticks=(0.25, 0.5, 1, 2, 4, 8)):
    a.set_xticks(list(ticks)); a.set_xticklabels([f"{t:g}" for t in ticks]); a.xaxis.set_minor_formatter(NullFormatter())

from lfmrf import *
torch.set_default_dtype(torch.float64)
TR = 10.0
COL = {0.05: "#1b9e77", 0.10: "#66a61e", 0.55: "#7570b3", 1.5: "#e7298a", 3.0: "#d95f02"}
LBL = {0.05: "50 mT", 0.10: "0.1 T", 0.55: "0.55 T", 1.5: "1.5 T", 3.0: "3 T"}
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})
ev = json.load(open("results/seg_eval.json")); evl = json.load(open("results/seg_eval_long.json"))
best, curves = {}, {}
for B0 in FIELDS:
    pts = {int(n): v for n, v in ev[str(B0)].items()}
    for k, v in evl.items():
        b, n = k.split("_")
        if float(b) == B0 and (int(n) not in pts or v[0] < pts[int(n)][0]):
            pts[int(n)] = v
    curves[B0] = pts
    cands = [(v[0], n, v[1], "eval") for n, v in pts.items()]
    for fn in glob.glob(f"results/per_B{B0}_N*.pt"):
        d = torch.load(fn, weights_only=False)
        cands.append((float(d["info"]["loss_starts"].min()), d["N"], d["trec"], "joint"))
    best[B0] = min(cands)
out = {LBL[b]: {"eff": v[0], "N": v[1], "train_s": v[1] * TR / 1000, "Trec_s": v[2] / 1000, "Trec_over_T1WM": v[2] / TISSUES[b]["WM"][0], "route": v[3],
                "ratio_vs_50mT": v[0] / best[0.05][0]} for b, v in best.items()}
json.dump(out, open("results/segmented_best.json", "w"), indent=1); print(json.dumps(out, indent=1))
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
for B0 in FIELDS:
    ns = sorted(curves[B0])
    ax[0].plot([n * TR / 1000 for n in ns], [curves[B0][n][0] for n in ns], "o-", color=COL[B0], label=LBL[B0], ms=3)
    e, n, tr, _ = best[B0]
    ax[1].bar(LBL[B0], n * TR / 1000, color=COL[B0]); ax[1].bar(LBL[B0], tr / 1000, bottom=n * TR / 1000, color=COL[B0], alpha=0.35)
    ax[1].text(LBL[B0], n * TR / 1000 + tr / 1000 + 0.2, f"{e / best[0.05][0]:.1f}×", ha="center", fontsize=8)
ax[0].set(xscale="log", yscale="log", xlabel="train duration (s)", ylabel="variance × total time (lower = better)", title="Segmented MRF: efficiency vs train length")
ax[0].legend(fontsize=7)
ax[1].set(ylabel="segment duration (s)", title="Best segment: train (dark) + recovery (light)\nlabel = scan time relative to 50 mT")
logx(ax[0]); plt.tight_layout(); plt.savefig("results/fig_segmented.png")
