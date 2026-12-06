# Changelog

## 0.5.0 — 2026-12-06

### Added
- `lfmrf.snr`: SNR-vs-field model with coil and body noise (`relative_snr`, crossover field as a parameter, or a power law), plus `scan_time_factor`, `voxel_edge_factor`, `local_exponent` and `equivalent_field`.
- Notebook 08 and `study/snr_study.py`.
- Tests for the model's limits (B0^1.75 below the crossover, B0 above), normalization and conversions.
- Zenodo DOI badge, citation section and author ORCID in the README and `CITATION.cff`.

### Results
- For the same voxel, 50 mT has 117–523× less SNR than 3 T, depending on the noise model.
- The 4.4× low-field design advantage in segmented MRF is worth about as much as raising the field from 50 mT to 76–82 mT.
- For the same precision and scan time, 50 mT needs voxels about 3.8–6.3× larger in each dimension than 3 T.

## 0.4.0 — 2026-11-30

### Added
- `b1_dictionary()`: dictionaries with B1 as a third dimension, so T1, T2 and B1 are estimated together.
- `refine()`: local least-squares-like fit of (T1, T2) or (T1, T2, B1) under any model (nominal, slice profile, variable TR).
- Notebook 07 and `study/run_b1_opt.py`, `study/b1_study.py`.
- Tests for B1 dictionaries, refinement in 2D and 3D, refinement with a slice profile, and B1 precision from the CRB.

### Results
- Ignoring a ±10% B1 error biases white-matter T1 by up to 7% and T2 by up to 16% at 50 mT; a B1 dictionary removes the bias and recovers B1 (0.900 ± 0.014 for a true 0.9).
- Estimating B1 costs 2% extra scan time for optimized trains but 4.6× (50 mT) and 8.0× (3 T) for Jiang 2015; B1-aware optimization adds about 1%.
- With both a slice profile and a B1 error in the data, only a model containing both gives correct T1/T2.

## 0.3.0 — 2026-11-29

### Added
- `lfmrf.sliceprofile`: Bloch-simulated slice profile of the protocol's sinc excitation (`sinc_slice_profile`), slice-integrated simulation (`apply_profile`), and a `profile=` option in `crb`, `make_dictionary`, `optimize` and `optimize_periodic`.
- Notebook 06 and `study/run_profile_opt.py`, `study/slice_profile_study.py`.
- Tests: centre flip angle, small-tip slice width, waveform identical to PyPulseq, flat-profile identity, integration convergence, profile-aware dictionary recovery, differentiability.

### Fixed
- `epg_fisp` kept a view of the full state at every time point, which used about 60 times more memory than needed for long trains (5.7 GB → 1 GB for a 1000-pulse, 8000-entry dictionary). Results are unchanged.

### Results
- Ignoring the slice profile of the 2D sinc pulse overestimates T2 by 19–54% at 50 mT (27–103% at 3 T) and shifts T1 by up to 15% (38% at 3 T); a profile-aware dictionary removes the bias (< 0.03%).
- With this profile, 3 T needs 1.7× (instead of 2.6×) the scan time of 50 mT for 100-pulse trains; designing with the profile in the loop gains 0% at 50 mT and 8% at 3 T.

## 0.2.0 — 2026-11-24

### Added
- Variable-TR trains: `epg_fisp`, `epg_periodic`, `crb`, `optimize` and `make_dictionary` accept a vector of TRs; `bloch_isochromats` too.
- `jiang2015_pattern()`: the published MRF-FISP flip angles and TRs of Jiang et al. (MRM 2015), taken from OpenMRF (MIT License).
- Notebook 05 and `study/run_jiang_matched.py`, `study/compare_jiang.py`: the published design vs CRB-optimized trains at 50 mT–3 T.
- Tests for variable TR (against Bloch), input checks and the Jiang pattern.

### Results
- With the same 1000 pulses and TRs, optimizing only the flip angles reduces the scan time needed for equal T1/T2 precision by 3.4× at 50 mT and 1.8× at 3 T. Dictionary matching agrees with the predicted precision within 5%.

## 0.1.0 — 2026-11-22

First release: batched EPG simulator (single shot and periodic steady state), Cramér–Rao bound, optimizers, dictionary matching, digital brain phantom, Pulseq export, command-line tool, notebooks 01–04 and the cross-field study.
