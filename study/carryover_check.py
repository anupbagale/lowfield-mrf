"""How much does carrying the modulated longitudinal states Z[k>0] between trains change the segmented designs?

epg_periodic (used for all segmented results up to v0.5) keeps only Z[0] from one train to the next.
epg_segmented (v0.6) carries the full longitudinal state. This script recomputes the CRB cost of the
optimized segmented trains (results/per_B*_N*.pt) with both models and the signal difference for WM/GM.
"""
import json, torch
torch.set_default_dtype(torch.float64)
from lfmrf import field_tissues, crb
from lfmrf.epg import epg_periodic, epg_segmented
out = {}
for B0 in (0.05, 0.1, 0.55, 1.5, 3.0):
    for N in (50, 100, 200):
        d = torch.load(f"results/per_B{B0}_N{N}.pt", weights_only=False)
        f, trec = d["flips"].reshape(1, -1), float(d["trec"])
        T1, T2 = field_tissues(B0)
        with torch.no_grad():
            c0 = crb(f, T1, T2, Trec=trec); c1 = crb(f, T1, T2, Trec=trec, segments=6)
            s0 = epg_periodic(f, T1[None], T2[None], Trec=trec)[0]; s1 = epg_segmented(f, T1[None], T2[None], Trec=trec, segments=6)[0]
        cost0 = float((c0["T1"] ** 2 + c0["T2"] ** 2).sum()); cost1 = float((c1["T1"] ** 2 + c1["T2"] ** 2).sum())
        dsig = (torch.linalg.norm(s1 - s0, dim=1) / torch.linalg.norm(s0, dim=1)).tolist()
        out[f"{B0}_{N}"] = {"B0": B0, "N": N, "Trec_ms": trec, "cost_ratio_segmented_over_periodic": cost1 / cost0,
                            "signal_diff_WM_GM": dsig}
        print(f"B0={B0:<5} N={N:<4} Trec={trec:6.0f} ms  cost ratio {cost1 / cost0:.3f}  signal diff WM {dsig[0]*100:.2f}% GM {dsig[1]*100:.2f}%")
json.dump(out, open("results/carryover_check.json", "w"), indent=1)
