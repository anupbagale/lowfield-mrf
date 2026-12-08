# lowfield-mrf

[![tests](https://github.com/anupbagale/lowfield-mrf/actions/workflows/tests.yml/badge.svg)](https://github.com/anupbagale/lowfield-mrf/actions/workflows/tests.yml)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24674068-blue.svg)](https://doi.org/10.5281/zenodo.24674068)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anupbagale/lowfield-mrf/blob/main/notebooks/01_mrf_foundations.ipynb)

**Design MR fingerprinting sequences for low-field MRI.** `lfmrf` is a small, tested PyTorch toolkit to simulate, optimize and export MR fingerprinting (MRF) sequences for portable 50–100 mT scanners, together with a full study of how the optimal design changes between 50 mT and 3 T.

Low-field MRI is cheap, portable and could bring MRI to places that have none. Most MRF sequences, however, were designed for 1.5–3 T hospital scanners. At low field, T1 is much shorter, RF heating (SAR) is negligible, and SNR is low, so the best sequence looks different. This repository lets you design one in a few lines and send the result to a scanner as a [Pulseq](https://pulseq.github.io/) file.

<p align="center"><img src="docs/figures/fig_segmented.png" width="820" alt="Segmented MRF efficiency per field strength"></p>

*At matched SNR, segmented MRF at 3 T needs 4.4× the scan time of 50 mT for the same T1/T2 precision. Short T1 speeds up both encoding and recovery (see [Results](#results)).*

## Features

- **Fast, batched EPG simulator** of inversion-prepared MRF-FISP: many trains × many tissues in one call, differentiable in PyTorch. Validated against a brute-force Bloch simulation to 1e-12.
- **Segmented acquisitions:** the exact periodic steady state of trains repeated with a recovery delay, the way low-field scanners acquire Cartesian MRF.
- **Cramér–Rao bound (CRB)** of T1/T2 with complex M0 (and optionally B1) as unknowns, differentiable with respect to the flip angles.
- **Optimizers** for single-shot trains and for joint flip-angle + recovery design, with flip-angle and SAR (RMS) constraints.
- **Dictionary matching** and a **digital brain phantom** to check designs end to end.
- **Pulseq export** of a segmented 2D Cartesian MRF-FISP sequence, with realistic low-field hardware limits.
- **Command-line tool:** `lfmrf design --field 0.05 --n 100 --pulseq`.
- **Built-in tissue values** at 50 mT, 0.1 T, 0.55 T, 1.5 T and 3 T, with sources.
- **Variable-TR trains** and the **published MRF-FISP pattern of Jiang et al. 2015** (`lf.jiang2015_pattern()`) for comparison.
- **Slice profiles:** a Bloch simulation of the protocol's sinc pulse gives the flip angle across the slice; the CRB, dictionaries and optimizer can all use the slice-integrated signal (`profile=lf.sinc_slice_profile()`).
- **B1 estimation:** B1 dictionaries (`lf.b1_dictionary`) estimate the transmit-field scale with T1 and T2, and `lf.refine` does a least-squares-like local fit of (T1, T2[, B1]) under any model.
- **SNR vs field:** a coil + body noise model (`lf.relative_snr`) turns matched-SNR design results into scan-time and voxel-size factors between field strengths.

## Installation

```bash
git clone https://github.com/anupbagale/lowfield-mrf
cd lowfield-mrf
pip install -e ".[pulseq]"        # or ".[dev]" for tests and notebooks
```

Requires Python ≥ 3.9, NumPy and PyTorch (CPU is enough). Pulseq export needs `pypulseq`.

## Quick start

```python
import torch
import lfmrf as lf

# Optimize a 100-pulse MRF train for white/gray matter at 50 mT
flips, info = lf.optimize(B0=0.05, N=100)

# Predicted precision (relative std of T1 and T2 at a per-sample noise of 2% of M0)
T1, T2 = lf.field_tissues(0.05)
print(lf.crb(flips[None], T1, T2, sigma=0.02))

# Compare with a generic sinusoidal train of the same length
print(lf.crb(lf.sinusoidal_schedule(100), T1, T2, sigma=0.02))

# Export a scanner-ready Pulseq file (80 x 80, 15 mT/m, 20 T/m/s)
from lfmrf.pulseq import build_mrf_seq
seq, timing = build_mrf_seq(flips.numpy(), B0=0.05, Trec=0.8)
seq.write("lowfield_mrf.seq")
```

From the command line:

```bash
lfmrf tissues                                                 # built-in relaxation times and sources
lfmrf design --field 0.05 --n 100 --segmented --pulseq --out my_protocol
lfmrf design --t1 275 327 --t2 102 102 --n 150 --amax 120 --out custom_tissues
```

`design` writes `<out>_flips.txt`, `<out>.json` (settings and predicted precision) and, with `--pulseq`, `<out>.seq`.

## Notebooks

| Notebook | What you learn | Colab |
|---|---|---|
| [01 Foundations](notebooks/01_mrf_foundations.ipynb) | EPG from scratch, checking it against Bloch, dictionary matching, the CRB, a first optimization | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anupbagale/lowfield-mrf/blob/main/notebooks/01_mrf_foundations.ipynb) |
| [02 Cross-field study](notebooks/02_cross_field_design_study.ipynb) | Optimal trains from 50 mT to 3 T, efficiency, transfer between fields, SAR, segmented acquisitions | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anupbagale/lowfield-mrf/blob/main/notebooks/02_cross_field_design_study.ipynb) |
| [03 Validation at 50 mT](notebooks/03_validation_50mT.ipynb) | Monte Carlo vs CRB, phantom T1/T2 maps, B1-error bias | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anupbagale/lowfield-mrf/blob/main/notebooks/03_validation_50mT.ipynb) |
| [04 Pulseq protocol](notebooks/04_pulseq_protocol.ipynb) | Build, check and plot a 50 mT sequence | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anupbagale/lowfield-mrf/blob/main/notebooks/04_pulseq_protocol.ipynb) |
| [05 Jiang 2015 comparison](notebooks/05_jiang2015_comparison.ipynb) | The published MRF-FISP design vs optimized trains at every field | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anupbagale/lowfield-mrf/blob/main/notebooks/05_jiang2015_comparison.ipynb) |
| [06 Slice profiles](notebooks/06_slice_profile.ipynb) | The flip angle across a 2D slice, the T1/T2 bias it causes, and how to remove it | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anupbagale/lowfield-mrf/blob/main/notebooks/06_slice_profile.ipynb) |
| [07 B1 estimation](notebooks/07_b1_estimation.ipynb) | Flip-angle (B1) errors, B1 dictionaries, and B1 together with the slice profile | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anupbagale/lowfield-mrf/blob/main/notebooks/07_b1_estimation.ipynb) |
| [08 SNR vs field](notebooks/08_snr_vs_field.ipynb) | Realistic scan times and voxel sizes once the SNR difference between fields is included | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anupbagale/lowfield-mrf/blob/main/notebooks/08_snr_vs_field.ipynb) |

## Results

All results come from `study/` and are reproduced by notebook 02. They are compared at matched per-sample SNR and equal scan time. Optimal designs don't depend on SNR because the CRB scales linearly with noise.

| Finding | Number |
|---|---|
| Scan time needed at 3 T relative to 50 mT for equal T1/T2 precision, single-shot / segmented | 2.3× / 4.4× |
| Extra scan time of the published MRF-FISP pattern (Jiang 2015) vs an optimized train with the same 1000 pulses and TRs, at 50 mT vs at 3 T | 3.4× vs 1.8× |
| Extra scan time of a generic sinusoidal train at 50 mT vs at 3 T (N = 200) | 4.1× vs 1.8× |
| Extra scan time when a 3 T-optimized train is used at 50 mT | 1.14–1.48× |
| Scan time saved by allowing flips up to 180° at 50 mT vs at 3 T | 24% vs 7% |
| Best segmented design at 50 mT | 2 s train + 0.5–1 s recovery |
| Dictionary matching vs CRB-predicted precision | within 6% |
| T2 overestimation at 50 mT if the slice profile of the protocol's 2D sinc pulse is ignored (all trains tested) | +19% to +54% |
| Residual error with the slice-profile-aware model | < 0.03% |
| WM T1 / T2 error at 50 mT from a ±10% B1 error ignored by the dictionary | up to 7% / 16% |
| SNR at 50 mT relative to 3 T, same voxel (coil + body noise model, crossover 0.1–1 T, or B0^1.5) | 1/117 to 1/523 |
| Voxel edge needed at 50 mT for the same precision and scan time as 3 T, with the optimized designs | 3.8–6.3× |
| Extra scan time to estimate B1 too: optimized trains vs Jiang 2015 (50 mT) | 1.02× vs 4.6× |
| Phantom T2 variation at 50 mT, same scan time: 50 mT design / 3 T design / sinusoidal | 4.5–5.0% / 5.4–6.4% / 14–16% |

<p align="center">
<img src="docs/figures/fig_schedules.png" width="420" alt="Optimized trains per field">
<img src="docs/figures/fig_transfer_N100.png" width="360" alt="Transfer penalty matrix">
</p>
<p align="center"><img src="docs/figures/fig_phantom_N100.png" width="820" alt="Digital phantom maps at 50 mT"></p>

**Against the published design.** Keeping the exact length and TRs of the widely used MRF-FISP sequence of Jiang et al. (2015) and optimizing only its flip angles cuts the scan time needed for the same T1/T2 precision by 3.4× at 50 mT, but by only 1.8× at 3 T. Dictionary matching confirms the predicted precision within 5% (notebook 05).

<p align="center"><img src="docs/figures/fig_jiang.png" width="820" alt="Jiang 2015 pattern vs optimized trains"></p>

**Slice profiles.** A 2D slice-selective sinc pulse (1.6 ms, time-bandwidth 4, as in our Pulseq protocol) gives the nominal flip angle only at the slice centre. If the dictionary ignores this, T2 is overestimated by 19–54% at 50 mT (27–103% at 3 T) and T1 is off by up to 15% (up to 38% at 3 T), for every train tested, including Jiang 2015. A slice-profile-aware dictionary removes the bias completely. Modelling the profile costs some precision, and it reduces the low-field advantage: for 100-pulse trains, 3 T needs 2.6× the scan time of 50 mT with an ideal slice but 1.7× with this sinc profile, because the low-field designs use larger flip angles. Designing the train with the profile in the loop gains little (0% at 50 mT, 8% at 3 T): what matters is the dictionary (notebook 06).

<p align="center"><img src="docs/figures/fig_slice_profile.png" width="820" alt="Slice profile and the T1/T2 bias it causes"></p>

**B1 errors.** If the transmit field is 10% off and the dictionary assumes perfect flip angles, white-matter T1 and T2 at 50 mT are off by up to 7% and 16%. Making B1 a third dictionary dimension removes the bias, and dictionary matching then recovers B1 itself (0.900 ± 0.014 for a true 0.9 in a Monte Carlo test). For our optimized trains this costs only 2% more scan time; for the published Jiang 2015 pattern it costs 4.6× at 50 mT (8.0× at 3 T), because its B1 and T2 effects look alike. Real data contains both a slice profile and B1 errors: only a model with both gets T1 and T2 right (notebook 07).

<p align="center"><img src="docs/figures/fig_b1.png" width="820" alt="B1 errors and their correction"></p>

**Putting SNR back in.** All the comparisons above are at matched per-sample SNR, the fair way to compare designs. A real 50 mT scanner has 117–523× less SNR than 3 T for the same voxel (coil + body noise model with a crossover between 0.1 and 1 T, or the B0^1.5 rule of thumb). The low-field design advantage (4.4× in segmented MRF) is real but worth only about as much as raising the field from 50 mT to 76–82 mT. In practice the gap is closed with larger voxels: for the same precision and scan time, voxels about 3.8–6.3× larger in each dimension than at 3 T (notebook 08).

<p align="center"><img src="docs/figures/fig_snr.png" width="820" alt="SNR versus field strength and its effect on scan time and voxel size"></p>

The method and every assumption are described in [docs/method.md](docs/method.md).

## Validation

`pytest` (also run on every push by GitHub Actions) checks that:

- the EPG simulator matches a 720-isochromat Bloch simulation (to 1e-12), also with variable TRs, and that state truncation stays below 1e-6;
- batched and one-by-one simulations agree;
- the closed-form periodic steady state matches brute-force repetition;
- the finite-difference CRB matches one computed by automatic differentiation;
- noise-free dictionary matching recovers the true parameters, and phantom maps are close to truth;
- the slice profile is correct (nominal flip at the centre, small-tip width equal to the slice thickness, waveform identical to PyPulseq's), slice integration converges, and profile-aware dictionaries recover the truth;
- B1 dictionaries and local refinement recover T1, T2 and B1, also with a slice profile;
- the SNR model follows B0^1.75 below its crossover field and B0 above it, and its scan-time and voxel conversions are exact;
- the optimizer beats a constant train, the SAR cap holds, the Pulseq export passes PyPulseq's timing check, and the CLI runs.

## Reproducing the study

```bash
pip install -e ".[dev]"
cd study
python run_sweep.py 0.05,0.1,0.55 && python run_sweep.py 1.5,3.0      # main sweep (~30 min on 2 CPU cores)
python run_sweep2.py 0.05,0.1,0.55,1.5,3.0 && python run_extra.py && python run_extra2.py
python run_periodic.py 0.05,0.1,0.55,1.5,3.0 && python seg_eval.py && python run_long.py
python final_protocol.py && python validate.py 100
python run_jiang_matched.py 0.05,0.1,0.55,1.5,3.0 && python compare_jiang.py
python run_profile_opt.py 0.05,3.0 && python slice_profile_study.py
python run_b1_opt.py 0.05,3.0 && python b1_study.py
python snr_study.py
python analyze.py && python analyze2.py && python fig_segmented.py
```

Precomputed results are already in `study/results/`, so the notebooks run in seconds.

## Limitations

Single-voxel signal model; ideal inversion; no B0 or undersampling effects (the Cartesian segmented protocol is fully sampled). The slice profile is modelled through the effective flip angle at each position (rotation axis and through-slice phase are not), and the main cross-field results assume an ideal slice (see Slice profiles above). Cross-field design comparisons assume matched SNR; notebook 08 adds an SNR-vs-field scaling model (same coil geometry and bandwidth), which gives order-of-magnitude, not system-specific, numbers. The 0.1 T relaxation times are interpolated and the 1.5/3 T values are in vitro. The Pulseq protocol passes timing checks but has **not yet been run on a scanner**. If you have a low-field system and would like to try it, please open an issue.

## Roadmap

- [x] Compare against the published FISP-MRF schedule (Jiang et al. 2015) — notebook 05
- [ ] Compare against low-field protocols (OPTIMUM, the 50 mT Leiden protocol)
- [x] Slice-profile modelling for the sinc excitations — notebook 06
- [x] B1 as a dictionary dimension — notebook 07
- [x] SNR-vs-field model for realistic scan times and voxel sizes — notebook 08
- [ ] Phantom scan on a low-field system

## Related project

[mri-recon-tutorial](https://github.com/anupbagale/mri-recon-tutorial) is my companion project on the other half of the MRI pipeline: how images are reconstructed from k-space. It goes from the Fourier transform through undersampling and compressed sensing to deep learning, and ends with raw data from a real 0.3 T low-field scanner (M4Raw). This repository designs the sequence that acquires the data; the tutorial covers what happens to the data afterwards.

## Citing

If you use this code, please cite it. The software is archived on Zenodo; the DOI below always resolves to the latest version, and each release also has its own DOI.

> Bagale, A. (2026). *lowfield-mrf: MR fingerprinting sequence design for low-field MRI* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24674068

GitHub's "Cite this repository" button gives the same reference in APA and BibTeX formats (from [CITATION.cff](CITATION.cff)).

**Author:** Anup Bagale, independent researcher, Kathmandu, Nepal · ORCID [0009-0001-8261-7113](https://orcid.org/0009-0001-8261-7113)

## Acknowledgements

The tissue relaxation times come from O'Reilly & Webb (MRM 2022), Campbell-Washburn et al. (ISMRM 2020) and Stanisz et al. (MRM 2005). The CRB-optimization approach follows Zhao et al. (IEEE TMI 2019) and Lee et al. (MRM 2019). The EPG formalism follows Weigel (JMRI 2015). Sequences are written with [PyPulseq](https://github.com/imr-framework/pypulseq). The Jiang et al. (2015) flip-angle and TR lists are taken from [OpenMRF](https://github.com/OpenMRF/core-matlab) (MIT License; see `src/lfmrf/data/LICENSE-OpenMRF`), a related open-source Pulseq framework for MRF.

**AI assistance:** code and simulations in this repository were developed with the help of an AI assistant (Claude, Anthropic) and reviewed by the author.

## License

[MIT](LICENSE). Note that MR fingerprinting itself is covered by patents held by Case Western Reserve University; this toolkit is intended for research.
