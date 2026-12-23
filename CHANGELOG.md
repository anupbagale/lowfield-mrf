# Changelog

## 0.8.0 — 2026-12-23

### Added
- **First real low-field data:** notebook 11 and `study/real_data_osi2.py` run the reference T1/T2 analysis on open raw data from the OSI² ONE reference system at 48.5 mT (CaliberMRI phantom; Herthum & Schote 2026, Zenodo doi:10.5281/zenodo.21807140, CC BY 4.0), on both the measured and the authors' simulated raw data. `docs/figures/fig_real_osi2.png`, method.md §14. The data are downloaded by the notebook and are not part of the repository.
- `lfmrf.analysis.load_ismrmrd`: Cartesian 2D/3D ISMRMRD raw data to a `Scan`, with TIs or echo spacing from the Pulseq file; `read_seq_definitions`; `Scan.slice(z)` for 3D scans; `combine_coils` for 3D images.
- `lfmrf.analysis.cpmg_signal` and `fit_t2_epg`: a CPMG extended-phase-graph model with refocusing error (B1) and a joint T2/B1 fit.
- Hardware profile `osi2one-48mT` (48.5 mT, conservative 6 mT/m, 25 T/m/s, 20 µs RF dead time).
- `tests/test_real_data.py` (6 tests); `h5py` added to the `kit` and `dev` extras.

### Results
- Simulated data: T1 and T2 inclusions differ from nominal by 2.5% and 2.2% on average (at most 5%); maps agree with the authors' maps of the same data (r = 1.00).
- Measured T2: map agrees with the authors' map of the same raw data (r = 0.94, median ratio 0.99); inclusions #2-#5 within 5 ms of the published values; #1 reads 67 ms vs 59 ms published (vial about 4 pixels across).
- Measured T1: #1 and #4 agree with the published values; #2, #3 and #5 read 10-25% low. Through-plane partial volume (12.5 mm partitions) is one possible cause, but the published values come from the same data and are closer, so it cannot be the whole story; why the published values from the same data are closer is not resolved.

## 0.7.0 — 2026-12-09

### Added
- **Comparison with the Leiden 50 mT MRF protocol** (O'Reilly et al., MAGMA 2023): notebook 10, `study/leiden_opt.py`, `study/leiden_compare.py`, `docs/figures/fig_leiden.png`, method.md §13. The Leiden flip angles are not published, so trains are optimized here under the Leiden settings (240 pulses, TR 12 ms, TE 6 ms, flips ≤ 60°, 0.5 s between trains) and compared with trains under this project's settings, all with the same model.
- `optimize_periodic`: `trec_fixed=` (optimize the flips for a given recovery delay) and `segments=` (optimize with the carry-over model of v0.6).

### Results
- White/grey matter at 50 mT: the Leiden settings need 1.76× the scan time of this project's train for the same precision (2.04× with B1 estimated). The 60° limit explains almost all of it: with flips up to 90° the factor is 1.10×; this project's settings capped at 60° cost 1.98×; optimizing the recovery delay changes little (1.72×).
- Six phantom tubes (T1 150–1200 ms): long trains win; the Leiden settings need 16% less time than the best 100-pulse train (9% with B1 estimated). A generic sinusoid under the Leiden settings costs 3.35× for WM/GM (9.4× with B1).
- Monte Carlo matching at equal scan time reproduces the CRB within about 7%.
- Caveats: the stand-in trains may differ from the real Leiden train, and the fully sampled model does not reward the robustness to undersampling that long trains can give.

### Changed
- Roadmap: the OPTIMUM comparison needs a balanced-SSFP signal model, which lfmrf does not have yet.

## 0.6.0 — 2026-12-08

### Added
- **Phantom scan kit** (`lfmrf.kit.make_kit`, `lfmrf kit` on the command line): the optimized 50 mT MRF train as block-pulse and sinc-pulse sequences, an inversion-recovery spin echo (reference T1) and a multi-echo spin echo (reference T2), with one JSON file per sequence describing every ADC event, a scan protocol and a summary. Ready-made kits in `kit/default/` and `kit/halbach-50mT/`; instructions for collaborators in `docs/scan_kit.md`.
- `lfmrf.hardware`: scanner profiles (`default`, and a conservative `halbach-50mT` example) with overrides.
- `lfmrf.refseq`: `build_ir_se_seq` and `build_mese_seq`.
- `build_mrf_seq`: `hardware=`, `excitation="block"` (non-selective hard pulses), `dummies=` (segments without readout before the first line), and ADC labels + metadata in its output.
- `lfmrf.analysis`: loading raw data, sorting k-space with the kit's labels (readout oversampling cropped), reconstruction, coil combination, tube detection, T1 (IR) and T2 (MESE) fits, MRF dictionary matching and refinement, and a per-tube comparison table.
- `lfmrf.simulate`: a digital tube phantom and an MRzero wrapper for dry runs.
- `epg_segmented`: segmented steady state that carries the full longitudinal state (Z_k, k > 0) from one train to the next; `segments=` in `crb`, `make_dictionary` and `refine`; `Trec=` in `make_dictionary` and `refine`.
- `epg_fisp(inversion="b1")`: a block inversion pulse scaled by B1; `z_state=` and `return_state=` for chaining trains.
- Notebook 09, `study/dry_run.py`, `study/fig_dry_run.py`, `study/carryover_check.py`, `tests/test_kit.py` (10 tests; the MRzero one runs only if MRzero is installed).

### Fixed (found by the MRzero dry run)
- The segmented model (`epg_periodic`) kept only Z0 between trains. The FISP gradient also leaves spatially modulated longitudinal magnetization that survives the inversion; ignoring it changed the fingerprint of a T1 = 1200 ms tube by 4.1% and biased its T1 by 6% (T2 by 2.5%). For the study's optimized brain designs the CRB changes by at most 2% and the WM/GM fingerprints by at most 1.2%, so the published comparisons stand. `epg_periodic` is unchanged; the kit uses `epg_segmented`.
- The first IR reference had no saturation after the readout, which biased T1 of long-T1 tubes by 4–6% when the flip angles were 10% off; an unspoiled saturation pulse caused stimulated echoes instead (−5%). It now uses an RF- and gradient-spoiled saturation pulse (bias ≤ 0.4%).

### Results
- Dry run (6 tubes, T1/T2 150/50 to 1200/400 ms): with perfect B0/B1 and no noise, references within 0.1% and MRF within 0.4% of the true values; with B1 = 0.9, B0 ±100 Hz and noise, MRF T1 within 1.7% and T2 within 1% (4.4% for the 1200/400 ms tube), B1 estimated within about 0.02.
- MRzero's default pathway thresholds change long MRF trains by 1–3%; `simulate_mrzero` uses stricter settings.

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
