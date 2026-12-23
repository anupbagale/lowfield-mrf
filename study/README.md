# Study: MRF design from 50 mT to 3 T

Scripts that produced every number in the main README. Run them from this folder with the package installed (`pip install -e "..[dev]"`). Results are written to `results/`, and precomputed results are already there.

| Script | What it does | Time (2 CPU cores) |
|---|---|---|
| `run_sweep.py FIELDS` | Optimizes trains of N = 25, 50, 100, 200, 400 at the given fields | ~10 min per field |
| `run_sweep2.py FIELDS` | Adds N = 35, 70, 140, 280 | ~4 min per field |
| `run_extra.py`, `run_extra2.py` | Constraint variants: SAR cap, max flip 60/180°, B1 as unknown | ~15 min |
| `run_periodic.py FIELDS` | Joint flip + recovery optimization for segmented acquisitions (N = 50, 100, 200) | ~10 min per field |
| `seg_eval.py` | Segmented efficiency of every single-shot design over a grid of recovery delays | ~3 min |
| `run_long.py` | Longer trains (N = 560, 800) and an extended recovery grid at 0.55–3 T | ~20 min |
| `final_protocol.py` | Re-optimizes the 50 mT design for the exact Pulseq timing and writes the `.seq` file | ~4 min |
| `validate.py N` | Monte Carlo, digital phantom and B1-bias validation at 50 mT | ~10 min |
| `run_jiang_matched.py FIELDS` | Optimizes 1000 flip angles with the exact TRs of Jiang et al. 2015 | ~6 min per field |
| `compare_jiang.py` | Jiang 2015 vs optimized at every field, Monte Carlo check at 50 mT, `fig_jiang.png` | ~10 min |
| `run_profile_opt.py FIELDS` | Optimizes 100-pulse trains with the sinc slice profile in the loop | ~11 min per field |
| `slice_profile_study.py` | T1/T2 bias from ignoring the slice profile, profile-model consistency, precision cost, `fig_slice_profile.png` | ~10 min |
| `run_b1_opt.py FIELDS` | Optimizes 100-pulse trains with B1 as an extra unknown | ~1 min per field |
| `b1_study.py` | Bias from ignoring B1, cost of estimating B1, B1-dictionary Monte Carlo, B1 + slice profile, `fig_b1.png` | ~12 min |
| `snr_study.py` | SNR-vs-field model combined with the design efficiencies: scan-time and voxel-size factors, `fig_snr.png` | seconds |
| `analyze.py`, `analyze2.py`, `fig_segmented.py` | Summaries (`summary*.json`, `segmented_best.json`) and figures | ~3 min |
| `carryover_check.py` | CRB of the segmented designs with the v0.5 (Z0-only) and v0.6 (carry-over) steady-state models | ~1 min |
| `dry_run.py`, `fig_dry_run.py` | Scan-kit dry run: the `../kit/default` sequences simulated with MRzero and analysed, `fig_dry_run.png` (needs `MRzeroCore`) | ~15 min |
| `real_data_osi2.py` | The reference T1/T2 analysis on open 48.5 mT raw data (OSI² ONE, CaliberMRI phantom), measured and simulated, `fig_real_osi2.png`. Needs the two zip files from doi:10.5281/zenodo.21807140 unzipped into `data/osi2/` (notebook 11 does this) and `h5py`, `pydicom`, `nibabel` | ~2.5 min |
| `leiden_opt.py <config>`, `leiden_compare.py` | Trains optimized under the Leiden 50 mT settings and under this project's (7 configs), their comparison, `fig_leiden.png` | ~2.5 h + 5 min |

Files in `results/`: `opt_B{field}_N{N}.pt` (single-shot designs), `per_B{field}_N{N}.pt` (segmented designs), `extra_*.pt` (constraint variants), `jiangmatched_B{field}.pt` (Jiang-length designs), `jiang_comparison.json`, `profileopt_B{field}_N100.pt` (slice-profile-aware designs), `slice_profile.json`, `b1opt_B{field}_N100.pt` (B1-aware designs), `b1.json`, `snr.json`, `carryover_check.json`, `dry_run.json`, `dry_run_maps.npz`, `leiden_*.pt`, `leiden_compare.json`, `real_osi2.json`, JSON summaries, figures, phantom maps, and `lowfield_mrf_50mT.seq` with its flip angles.
