# Changelog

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
