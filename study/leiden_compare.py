"""Compare this project's 50 mT design with trains optimized under the Leiden protocol's settings.

Needs results/leiden_*.pt from leiden_opt.py. All protocols are evaluated with the same model: the
segmented steady state with carry-over (epg_segmented), CRB with complex M0, sigma = 1 per time point.
Efficiency = (sum of relative CRB variances) x (segment duration); "relative scan time" is the scan time
each protocol needs for the same precision as this project's published train (lower is better).
A Monte Carlo check matches noisy fingerprints at equal scan time to confirm the CRB ranking.

Writes results/leiden_compare.json and results/fig_leiden.png.
"""
import json
import numpy as np, torch
torch.set_default_dtype(torch.float64)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lfmrf import crb, field_tissues, epg_segmented, sinusoidal_schedule
from lfmrf.dictionary import make_dictionary, match
from lfmrf.simulate import TUBES_50MT

TI = 10.0
BRAIN = field_tissues(0.05)
TUBES = (torch.tensor([t[0] for t in TUBES_50MT]), torch.tensor([t[1] for t in TUBES_50MT]))
pub = np.loadtxt("results/lowfield_mrf_50mT_flips.txt")


def load(name):
    d = torch.load(f"results/leiden_{name}.pt", weights_only=False)
    c = d["cfg"]
    return {"flips": d["flips"].numpy(), "TR": c["TR"], "TE": c["TE"], "Trec": float(d["trec"]), "amax": c["amax"]}


P = {
    "this project (published train)": {"flips": pub, "TR": 10.0, "TE": 4.13, "Trec": 780.0, "amax": 90.0},
    "Leiden settings, optimized for brain": load("leiden_brain"),
    "Leiden settings, optimized for tubes": load("leiden_tubes"),
    "Leiden settings, generic sinusoid": {"flips": sinusoidal_schedule(240, lobe=120, lo=5.0, hi=60.0)[0].numpy(),
                                         "TR": 12.0, "TE": 6.0, "Trec": 500.0, "amax": 60.0},
    "this project's settings, optimized for tubes": load("ours_tubes"),
    "this project's settings, re-optimized for brain": load("ours_brain"),
}
ABL = {
    "Leiden settings (240 pulses, <=60 deg, Trec 0.5 s)": load("leiden_brain"),
    "... with flips up to 90 deg": load("N240_a90_brain"),
    "... with optimized recovery delay": load("N240_trec_brain"),
    "this project's settings with flips <=60 deg": load("N100_a60_brain"),
    "this project's settings (100 pulses, <=90 deg)": load("ours_brain"),
}


def seg_s(p):
    return (TI + len(p["flips"]) * p["TR"] + p["Trec"]) / 1000


def evaluate(p, tissues, with_b1=False):
    T1, T2 = tissues
    f = torch.tensor(p["flips"])[None]
    with torch.no_grad():
        r = crb(f, T1, T2, Trec=p["Trec"], TR=p["TR"], TE=p["TE"], TI=TI, segments="auto", with_b1=with_b1)
    cost = float((r["T1"] ** 2 + r["T2"] ** 2).sum())
    return {"cost_x_time": cost * seg_s(p), "rel_sd_T1": r["T1"][0].tolist(), "rel_sd_T2": r["T2"][0].tolist(),
            "segment_s": seg_s(p)}


out = {"protocols": {}, "ablation": {}}
ref = {k: evaluate(P["this project (published train)"], t)["cost_x_time"] for k, t in (("brain", BRAIN), ("tubes", TUBES))}
ref_b1 = {k: evaluate(P["this project (published train)"], t, True)["cost_x_time"] for k, t in (("brain", BRAIN), ("tubes", TUBES))}
print(f"{'protocol':52s} {'seg (s)':>7s} {'brain':>7s} {'tubes':>7s} {'brain+B1':>9s} {'tubes+B1':>9s}")
for name, p in P.items():
    row = {"segment_s": seg_s(p), "n_pulses": len(p["flips"]), "TR_ms": p["TR"], "max_flip": float(np.max(p["flips"])),
           "Trec_ms": p["Trec"], "flips": [float(x) for x in p["flips"]]}
    for k, t in (("brain", BRAIN), ("tubes", TUBES)):
        e, eb = evaluate(p, t), evaluate(p, t, True)
        row[f"rel_time_{k}"] = e["cost_x_time"] / ref[k]
        row[f"rel_time_{k}_with_B1"] = eb["cost_x_time"] / ref_b1[k]
        row[f"b1_cost_{k}"] = eb["cost_x_time"] / e["cost_x_time"]
        row[f"crb_{k}"] = e
    out["protocols"][name] = row
    print(f"{name:52s} {row['segment_s']:7.2f} {row['rel_time_brain']:7.2f} {row['rel_time_tubes']:7.2f} "
          f"{row['rel_time_brain_with_B1']:9.2f} {row['rel_time_tubes_with_B1']:9.2f}")
print("\nablation (brain, relative scan time for equal precision; 1 = this project's settings re-optimized)")
ref_abl = evaluate(ABL["this project's settings (100 pulses, <=90 deg)"], BRAIN)["cost_x_time"]
for name, p in ABL.items():
    v = evaluate(p, BRAIN)["cost_x_time"] / ref_abl
    out["ablation"][name] = {"rel_time": v, "Trec_ms": p["Trec"], "max_flip": float(np.max(p["flips"]))}
    print(f"  {name:52s} {v:6.2f}  (Trec {p['Trec']:.0f} ms)")

# ------------------------------------------------------------------ Monte Carlo at equal scan time
rng = np.random.default_rng(0)
mc_names = ["this project (published train)", "Leiden settings, optimized for brain", "Leiden settings, generic sinusoid"]
T_TOTAL = 60.0           # s of scanning per voxel's fingerprint repetitions (only ratios matter)
SIGMA0 = 0.02            # noise per time point for one repetition
mc = {}
for name in mc_names:
    p = P[name]
    n_rep = T_TOTAL / seg_s(p)                       # repetitions that fit in the same time
    sigma = SIGMA0 / np.sqrt(n_rep)
    kw = dict(TR=p["TR"], TE=p["TE"], TI=TI, Trec=p["Trec"])
    D, T1v, T2v, _ = make_dictionary(p["flips"], (220, 420), (75, 135), step=0.002, **kw)
    T1, T2 = BRAIN
    clean = epg_segmented(torch.tensor(p["flips"])[None], T1[None], T2[None], **{k: v for k, v in kw.items()})[0]
    res = {}
    for j, tname in enumerate(("WM", "GM")):
        # crb's sigma is the SD of the real and of the imaginary part of each time point
        noise = sigma * (rng.standard_normal((400, clean.shape[1])) + 1j * rng.standard_normal((400, clean.shape[1])))
        s = clean[j][None] + torch.as_tensor(noise)
        t1, t2 = match(s, D, T1v, T2v)
        res[tname] = {"sd_T1_pct": float(100 * t1.std() / T1[j]), "sd_T2_pct": float(100 * t2.std() / T2[j]),
                      "bias_T1_pct": float(100 * (t1.mean() / T1[j] - 1)), "bias_T2_pct": float(100 * (t2.mean() / T2[j] - 1))}
        r = crb(torch.tensor(p["flips"])[None], T1, T2, sigma=sigma, Trec=p["Trec"], TR=p["TR"], TE=p["TE"], TI=TI,
                segments="auto")
        res[tname]["crb_T1_pct"] = float(100 * r["T1"][0, j])
        res[tname]["crb_T2_pct"] = float(100 * r["T2"][0, j])
    mc[name] = res
    print(name, {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in res.items()})
out["monte_carlo"] = {"total_time_s": T_TOTAL, "sigma_per_point_one_repetition": SIGMA0, "results": mc}
json.dump(out, open("results/leiden_compare.json", "w"), indent=1)

# ----------------------------------------------------------------------------------------- figure
fig = plt.figure(figsize=(14.5, 9.5))
gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.42)
ax = fig.add_subplot(gs[0, :2])
cols = {"this project (published train)": "#2471a3", "Leiden settings, optimized for brain": "#c0392b",
        "Leiden settings, optimized for tubes": "#e67e22", "Leiden settings, generic sinusoid": "#7f8c8d"}
for name, c in cols.items():
    p = P[name]
    t = TI + np.arange(len(p["flips"])) * p["TR"]
    ax.plot(t / 1000, p["flips"], c=c, label=f"{name} ({len(p['flips'])} x {p['TR']:.0f} ms, then {p['Trec'] / 1000:.2f} s)")
ax.set_xlabel("time in segment (s)")
ax.set_ylabel("flip angle (deg)")
ax.set_title("Flip trains (one segment; the recovery delay follows)", fontsize=10)
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
ax = fig.add_subplot(gs[0, 2])
names = list(P)
y = np.arange(len(names))
ax.barh(y - 0.2, [out["protocols"][n]["rel_time_brain"] for n in names], 0.4, color="#5d6d7e", label="WM/GM")
ax.barh(y + 0.2, [out["protocols"][n]["rel_time_tubes"] for n in names], 0.4, color="#d4ac0d", label="6 phantom tubes")
SHORT = {"this project (published train)": "published train", "Leiden settings, optimized for brain": "Leiden settings,\nopt. for brain",
         "Leiden settings, optimized for tubes": "Leiden settings,\nopt. for tubes", "Leiden settings, generic sinusoid": "Leiden settings,\nsinusoid",
         "this project's settings, optimized for tubes": "our settings,\nopt. for tubes", "this project's settings, re-optimized for brain": "our settings,\nopt. for brain"}
ax.set_yticks(y, [SHORT[n] for n in names], fontsize=8)
ax.invert_yaxis()
ax.axvline(1, c="k", lw=0.8)
ax.set_xlabel("scan time for equal precision\n(relative to the published train)")
ax.set_title("Efficiency (CRB, carry-over model)", fontsize=10)
ax.legend(fontsize=8)
ax = fig.add_subplot(gs[1, :2])
an = list(ABL)
ax.barh(np.arange(len(an)), [out["ablation"][n]["rel_time"] for n in an], color="#8e44ad")
ax.set_yticks(np.arange(len(an)), an, fontsize=8)
ax.invert_yaxis()
ax.axvline(1, c="k", lw=0.8)
ax.set_xlabel("scan time for equal precision, WM/GM (relative to this project's settings, re-optimized)")
ax.set_title("Which setting matters? (every train optimized for WM/GM at 50 mT)", fontsize=10)
ax = fig.add_subplot(gs[1, 2])
for k, (name, c) in enumerate(zip(mc_names, ("#2471a3", "#c0392b", "#7f8c8d"))):
    for j, (tn, mk) in enumerate((("WM", "o"), ("GM", "s"))):
        r = mc[name][tn]
        ax.plot(r["crb_T1_pct"], r["sd_T1_pct"], mk, c=c, ms=7, label=name if j == 0 else None)
        ax.plot(r["crb_T2_pct"], r["sd_T2_pct"], mk, c=c, ms=7, mfc="none")
lim = ax.get_xlim()[1] * 1.1
ax.plot([0, lim], [0, lim], "k:", lw=0.8)
ax.set_xlabel("CRB prediction (%)")
ax.set_ylabel("Monte Carlo SD (%)")
ax.set_title("Same scan time: CRB vs matching\n(filled T1, open T2; o WM, s GM)", fontsize=10)
ax.legend(fontsize=7)
fig.suptitle("This project's 50 mT design vs trains optimized under the Leiden 50 mT protocol's settings", fontsize=12)
fig.savefig("results/fig_leiden.png", dpi=130, bbox_inches="tight")
print("saved results/fig_leiden.png")
