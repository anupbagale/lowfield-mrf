# Method

This page explains what `lfmrf` computes and every assumption behind the study in `study/`.

## 1. Sequence

Inversion-prepared **MRF-FISP**: an ideal inversion, a delay TI = 10 ms, then N RF pulses with flip angles α₁…α_N, TR = 10 ms and TE = 3 ms. After each echo, an unbalanced gradient dephases the magnetization by one full cycle across the voxel. That makes the signal insensitive to intravoxel B0 offsets, which is useful on permanent magnets.

In a **segmented** acquisition the train is repeated once per k-space line, with a recovery delay T_rec after each train. Every time point then becomes a fully sampled Cartesian image. Low-field MRF is commonly acquired this way.

## 2. Extended phase graphs (EPG)

The magnetization of a voxel is written as Fourier coefficients over the dephasing cycle: transverse states F⁺ₖ, F⁻ₖ and longitudinal states Zₖ. One TR is three linear operations:

| Operation | Physics | Effect |
|---|---|---|
| RF | rotation by α about x | mixes F⁺ₖ, F⁻ₖ, Zₖ within each k (Weigel 2015, Eq. 15) |
| relaxation | over time t | F × e^(−t/T2); Z × e^(−t/T1); Z₀ regrows toward M0 |
| gradient | one dephasing cycle | F⁺ₖ → F⁺ₖ₊₁, F⁻ₖ → F⁻ₖ₋₁, F⁺₀ ← conj(F⁻₁) |

The measured echo is F⁺₀ at TE. TR may vary from pulse to pulse (pass a vector of N values). `lfmrf.epg_fisp` keeps 60 states. Against a full-state reference the truncation error is below 1e-6 for brain tissue, and the full-state EPG matches a 720-isochromat Bloch simulation to 1e-12 (`tests/test_physics.py`). Trains and tissues are batched, so a dictionary of tens of thousands of entries is one call.

### Periodic steady state

For segmented acquisitions, the magnetization before each inversion settles to a value m that repeats every segment. The EPG is affine in m, so with two simulations (m = 1 and m = 0) giving signals s₁, s₀ and final longitudinal magnetizations z₁, z₀:

```
z(m) = z₀ + m (z₁ − z₀),     m = 1 − (1 − z(m)) e^(−T_rec/T1)
⇒ m = (1 − E + E z₀) / (1 − E (z₁ − z₀)),  E = e^(−T_rec/T1)
signal = s₀ + m (s₁ − s₀)
```

This assumes residual transverse magnetization is spoiled before the next inversion. `lfmrf.epg_periodic` implements it, and it matches brute-force repetition to 1e-12.

It also assumes that only the uniform longitudinal magnetization Z₀ survives from one train to the next. The unbalanced FISP gradient leaves spatially modulated longitudinal states Z_k (k > 0) as well; they relax with T1 only, are inverted with the rest, and the next train converts them back into signal. `lfmrf.epg_segmented` (v0.6) starts from the closed-form solution above and plays a few more trains carrying the full longitudinal state; four extra trains converge to better than 1e-4 for T1 ≤ 1.2 s at T_rec = 0.78 s. For the optimized brain designs of the study the difference is small (CRB cost within 2%, WM/GM fingerprints within 1.2%, `study/carryover_check.py`), but for long-T1 materials it reaches several percent; it was found by the MRzero dry run (§12).

## 3. Cramér–Rao bound

With complex Gaussian noise of standard deviation σ per real/imaginary component, the Fisher information of the parameters θ is

```
F = Re(Jᴴ J) / σ²,      Var(θ̂ᵢ) ≥ [F⁻¹]ᵢᵢ
```

where J is the Jacobian of the N signal samples with respect to θ = (T1, T2, |M0|, phase of M0[, B1]). Including M0 magnitude and phase as unknowns matters, because in practice neither is known. `lfmrf.crb` builds J by central finite differences (relative step 1e-4), batched with the base simulation. It agrees with a PyTorch `jacfwd` Jacobian to 1e-6 relative and stays differentiable with respect to the flip angles.

**Cost.** The sum over white and gray matter of the relative variances (σ_T1/T1)² + (σ_T2/T2)², at σ = 1. Because averaging reduces variance as 1/time, **variance × scan time** is a fair efficiency measure across train lengths. The ratio of two costs is the extra scan time one design needs to match the other's precision. Since the CRB scales linearly with σ, **the optimal design does not depend on SNR**, only absolute precision does.

## 4. Optimization

A train is parametrized by K = max(8, N/10) control points, linearly interpolated to N values and mapped to [0, α_max] by a sigmoid. That keeps trains smooth and the problem small (Scope Crafts et al. 2022 use a similar low-dimensional idea). An optional RF-power cap scales the train so its RMS flip angle stays at or below a limit. This is a simple stand-in for SAR, which grows roughly with B0². Adam (learning rate 0.08, cosine decay, 400 iterations) runs from several random starts, and the best start is kept. The final losses of different starts typically differ by 2–5%, so differences smaller than that between designs are not meaningful.

`optimize_periodic` adds log(T_rec) as a parameter and minimizes (cost × segment duration) in the periodic steady state.

## 5. Tissue values

| Field | WM T1/T2 (ms) | GM T1/T2 (ms) | Source |
|---|---|---|---|
| 50 mT | 275 / 102 | 327 / 102 | O'Reilly & Webb, MRM 2022 (in vivo) |
| 0.1 T | 334 / 89 | 401 / 94 | power-law interpolation (assumption) |
| 0.55 T | 539 / 64 | 660 / 76 | Campbell-Washburn et al., ISMRM 2020 (in vivo MRF) |
| 1.5 T | 884 / 72 | 1124 / 95 | Stanisz et al., MRM 2005 (in vitro) |
| 3 T | 1084 / 69 | 1820 / 99 | Stanisz et al., MRM 2005 (in vitro) |

CSF: T1/T2 = 3695/1584 ms (50 mT), used at all fields.

## 6. Validation

- **Monte Carlo:** 1000 noise realizations matched to a 1% grid dictionary; the spread agrees with the CRB within 6%.
- **Digital phantom:** a procedural 2D brain (CSF, sulcated cortex, WM, ventricles, deep gray nuclei; PD 1.0 / 0.80 / 0.69) simulated voxel-wise with noise and matched to a full-range dictionary (T1 100–5000 ms, T2 20–2500 ms, 1.5% steps).
- **B1 errors:** signals simulated with ±10% flip-angle error and matched to a dictionary that assumes none. This gives bias up to 7% in T1 and 12% in T2 for all trains tested, so B1 should be mapped or added to the dictionary.

## 7. Pulseq protocol

Segmented 2D Cartesian MRF-FISP: block inversion (1 ms) and spoiler, TI, then per TR a sinc excitation (1.6 ms, time-bandwidth 4, 8 mm slice), phase-encode prephaser, readout (80 samples, 3.2 ms), and an unrewound readout-direction spoiler (2 cycles per voxel) with the phase encoding rewound. Hardware limits: 15 mT/m, 20 T/m/s, B0 = 50 mT, giving a minimum TE of 4.13 ms and a minimum TR of 8.9 ms. The study's protocol (`study/results/lowfield_mrf_50mT.seq`) uses N = 100, TR 10 ms, a recovery of 0.78 s and 80 phase-encoding lines, for 2.4 min per slice.

## 8. Comparison with the published MRF-FISP design

`lf.jiang2015_pattern()` returns the 1000 flip angles (0–70°) and TRs (11.7–14.3 ms, 13.1 s) of Jiang et al. (2015), unchanged from OpenMRF. `study/run_jiang_matched.py` optimizes 1000 flip angles with exactly those TRs at each field (3 starts, 300 iterations), so the published and optimized trains differ only in their flip angles. `study/compare_jiang.py` reports the ratio of their CRB costs (the extra scan time of the published pattern), compares with the most efficient optimized design (variance × time), and checks the precision with dictionary matching at 50 mT (500 realizations per tissue, 1% grid). All designs use TE = 3 ms and TI = 10 ms.

## 9. Slice profiles

A slice-selective pulse rotates spins at position z through an effective angle α_eff(z) ≠ α. `lf.sinc_slice_profile()` rebuilds the sinc waveform exactly as `pypulseq.make_sinc_pulse` does (1.6 ms, time-bandwidth 4, apodization 0.5, 8 mm) and integrates the Bloch equations with the slice-selection gradient (bandwidth / thickness, in Hz/m) at 40 Gauss–Legendre positions on one half of the symmetric slice, out to 1.5 slice thicknesses. For magnetization starting along z, α_eff = arctan2(|Mxy|, Mz). This is tabulated for nominal angles 0–180° in 2.5° steps, because the profile changes shape with α. During a train, each position is simulated with its own effective angles (linear interpolation in the table, differentiable), and the signals are summed with the quadrature weights. The rotation axis and the through-slice phase are not modelled, the usual approximation in MRF slice-profile correction. With 40 positions the integrated signal is within 0.1% of a 128-position reference.

`study/slice_profile_study.py` simulates slice-integrated "measured" signals and fits them noise-free (coarse dictionary, grid walk, refinement to 0.05%) with the nominal-flip model and with the profile model. The CRB cost with and without the profile and the effect of designing with the profile in the loop (`optimize(..., profile=P)`, `study/run_profile_opt.py`) are reported in `slice_profile.json`.

## 10. B1 estimation

The transmit scale B1 multiplies every flip angle of the train. `lf.b1_dictionary` adds B1 as a third grid dimension (default 0.7–1.3 in steps of 0.02), so matching estimates (T1, T2, B1) together; `crb(..., with_b1=True)` gives the precision with B1 unknown, including the B1 standard deviation. `lf.refine` fits (T1, T2) or (T1, T2, B1) by a local grid search: a window of ±10% (2% steps) is moved until the best point is inside it, then refined in 0.2% and 0.05% steps. It accepts any model (nominal, slice profile, variable TR).

`study/b1_study.py` reports, at 50 mT and 3 T: the noise-free T1/T2 bias when the true B1 is 0.8–1.2 but the model assumes 1; the CRB cost of estimating B1 for optimized, B1-aware-optimized (`study/run_b1_opt.py`, `optimize(..., with_b1=True)`) and Jiang 2015 trains; a Monte Carlo test with a B1 dictionary at 50 mT (true B1 = 0.9, σ = 0.04, 500 realizations, 2% grids); and a noise-free test where the truth contains both the slice profile and B1 = 0.9, fitted with four models.

## 11. SNR versus field strength

The CRB comparisons are made at matched per-sample noise σ, which is right for comparing designs because the optimal design does not depend on σ. To convert them into realistic numbers, `lf.relative_snr` models the SNR of the same voxel and coil geometry at different fields. The signal scales as B0² (polarization × induced voltage). Coil and body noise resistances add; the coil part grows as B0^½ (skin effect) and the body part as B0², so

```
SNR(B0) ∝ B0² / sqrt(Bc^1.5 · B0^0.5 + B0²)
```

which tends to B0^1.75 below the crossover field Bc and to B0 above it. Bc depends on the coil and the body part and is treated as uncertain (0.1, 0.3 and 1 T are compared, together with the B0^1.5 power law). The scan time needed for equal precision and voxel size scales as (design efficiency) / SNR², and the voxel edge for equal precision and scan time as (time factor)^(1/6), because SNR is proportional to voxel volume. `study/snr_study.py` combines this with the single-shot, segmented and slice-profile efficiencies, and `lf.equivalent_field` expresses a design gain as the field step that would give the same improvement through SNR alone. Bandwidth, coil design and gradient differences between real systems are not modelled.

## 12. Phantom scan kit

`lfmrf.kit.make_kit` writes everything needed to test the 50 mT protocol on a phantom (see [scan_kit.md](scan_kit.md)): the optimized train as a block-pulse (non-selective) and a sinc (8 mm slice) MRF sequence, an inversion-recovery spin echo (6 TIs, 50–1600 ms) for reference T1 and a CPMG multi-echo spin echo (32 echoes, 10 ms) for reference T2, all 2D Cartesian with a 220 mm field of view, for a chosen hardware profile (`lfmrf.hardware`). Each sequence comes with a JSON file listing the k-space line and contrast of every ADC event, so the analysis (`lfmrf.analysis`) needs no scanner-specific ordering.

**Reference T1.** Every IR repetition ends with a saturation pulse and a fixed recovery delay, so all repetitions start from the same state and S(TI) = A + B·exp(−TI/T1) holds exactly for any inversion efficiency, even when T_rec is not much longer than T1. The saturation pulse is RF-spoiled (quadratic phase, 117°) and gradient-spoiled with an area that changes every repetition, otherwise its stimulated echoes build up over repetitions (−5% T1 bias for the 1200 ms tube in the first version). Without a saturation pulse, a flip-angle error leaves a TI-dependent longitudinal magnetization after the readout (−4% to −6% for long tubes at B1 = 0.9).

**Reference T2.** Mono-exponential fit of the echo magnitudes, skipping the first echo, which lacks the stimulated-echo contribution of the later echoes when the refocusing pulses are imperfect.

**MRF.** Dictionary with B1 as a third dimension (0.7–1.3, 4% grid steps in T1, T2 and B1), the segmented steady state with carry-over (§2), the slice profile for the sinc version (§9), and a block inversion that sees the same B1 as the train (`inversion="b1"`: Z → cos(180°·B1)·Z, transverse part spoiled). Tube values come from matching the tube-mean fingerprint and refining (T1, T2, B1) locally (`refine`); pixel maps come from the dictionary directly.

**Dry run.** `study/dry_run.py` simulates the four `.seq` files with MRzero (an independent, open-source Pulseq simulator based on phase distribution graphs) on six tubes (T1/T2 from 150/50 to 1200/400 ms) and runs the analysis. With perfect B0 and B1 and no noise, the references recover the true values within 0.1% and MRF within 0.4%. With B1 = 0.9 (±5% across the field of view), a ±100 Hz quadratic B0 field and noise (first-echo SNR about 50, about 5 per MRF frame), the references are within 2.5% and MRF within 1.7% in T1 and 1% in T2 except for the 1200/400 ms tube (T2 +4.4%); MRF estimates B1 within about 0.02. MRzero keeps only part of the magnetization pathways; its default thresholds change long MRF trains by 1–3%, so stricter settings are used (`lfmrf.simulate.simulate_mrzero`). The simulation contains no eddy currents, gradient non-linearity, coil ringing, B0 drift, off-resonance during the slice-selective pulses or slice profile (MRzero applies each RF pulse at once), so the sinc variant and those effects are left to a real scan.

## 13. Comparison with the Leiden 50 mT protocol

O'Reilly et al. (*MAGMA* 2023) ran 3D MRF on a 50 mT Halbach scanner with FISP (unbalanced readout, no RF spoiling), 240 pulses, TR 12 ms, TE 6 ms, flips ≤ 60°, block pulses, an inversion pulse and 0.5 s between trains, with flip angles optimized by the CRB for phantom tissues. The flip-angle values appear only in a figure, so `study/leiden_opt.py` optimizes trains under those settings with this project's method (`optimize_periodic` with `trec_fixed=500`, the carry-over model, 6 starts × 600 iterations for 240 pulses) and `study/leiden_compare.py` evaluates every train with the same model (CRB with complex M0, σ per real/imaginary component, segmented steady state with carry-over).

| Train (optimized for) | WM/GM | 6 tubes | WM/GM + B1 | tubes + B1 |
| --- | --- | --- | --- | --- |
| this project, published (WM/GM) | 1.00 | 1.00 | 1.00 | 1.00 |
| Leiden settings (WM/GM) | 1.76 | 0.68 | 2.04 | 0.79 |
| Leiden settings (tubes) | 1.82 | 0.58 | 1.95 | 0.63 |
| Leiden settings, generic sinusoid 5–60° | 3.35 | 1.15 | 9.38 | 2.40 |
| this project's settings (tubes, recovery 1.66 s) | 1.35 | 0.69 | 1.33 | 0.69 |

Values are scan times for the same precision relative to the published train. One-at-a-time changes from the Leiden settings, all optimized for WM/GM (relative to this project's settings re-optimized): 1.75 as published; 1.10 with flips up to 90°; 1.72 with the recovery delay optimized (819 ms); and this project's settings with flips ≤ 60° cost 1.98. So the flip-angle limit, not the train length or the recovery delay, explains almost all of the difference for brain tissue at 50 mT. For the tubes, which include long T1 values (up to 1200 ms), long trains are 16% more efficient than the best 100-pulse train (9% with B1 estimated). The published train, designed for WM/GM, is 1.7× less efficient than a tube-optimized one on the tubes; this does not affect the scan kit, which tests accuracy rather than efficiency.

A Monte Carlo check (400 noise realizations at equal scan time, matching to a 0.2% dictionary) gives standard deviations within about 7% of the CRB for all three trains tested, so the ranking holds for dictionary matching. Caveats: the Leiden train itself may differ from these stand-ins; the model is fully sampled, while the Leiden scan used 7.5–8.6× undersampling with matrix completion, and sequences optimized for the fully sampled CRB can be less robust to undersampling than conventional ones (Heesterbeek et al. 2023); a 60° block pulse of 200 µs and a 90° block pulse of 300 µs need the same peak B1 (about 20 µT), which may be the reason for the limit.

## 14. Real 48.5 mT data (OSI² ONE)

**Data.** Herthum & Schote (Zenodo 2026, doi:10.5281/zenodo.21807140, CC BY 4.0; paper arXiv:2608.19062): raw ISMRMRD data and Pulseq files from the OSI² ONE open-source reference system (B0 48.47 mT, single receive coil) of the CaliberMRI low-field phantom, plus the phantom's digital twin (nominal T1, T2 and PD per vial, 1 mm grid) and simulated raw data of the same sequences with the twin as object. Used here: a 3D inversion-recovery TSE (6 TIs 50-600 ms, TR 2 s, ETL 8, 58 × 58 × 16, 200 mm FOV, 12.5 mm partitions) and a 3D CPMG multi-echo spin echo (14 echoes, 13 ms spacing, TR 1.25 s, 44 × 44 × 10, 20 mm partitions).

**Reconstruction.** `load_ismrmrd` sorts each acquisition by its encode-step and contrast labels, removes the discarded samples and the 2× readout oversampling, and Fourier transforms; inversion times and the echo spacing come from the Pulseq `[DEFINITIONS]`. The inversion-centre to excitation time is TI + 4.1 ms in this sequence; a constant offset only changes B in S = A + B·exp(−TI/T1), so T1 is unaffected.

**Fits.** T1: the three-parameter IR fit of §12 on the phase-corrected complex signal. T2: the mono-exponential fit of §12 (first echo skipped), and `fit_t2_epg`, a CPMG EPG model (90° about x, refocusing about y, refocusing angle 180°·B1, T1 fixed at 1000 ms) fitted on a T2 × B1 grid. For refocusing near 180°, angles 180°(1−δ) and 180°(1+δ) give the same echo magnitudes, so B1 is only defined up to that reflection and the default grid takes B1 ≤ 1.

**Finding the vials.** The distortion at 48 mT is large (1602 ppm over 200 mm without shimming), so the twin is registered in four steps: (1) geometry, by correlating the measured image with the twin's PD map (vial walls are dark) over transpose, rotation, scale and shift; (2) vial identity, because the layout is nearly four-fold symmetric: among the best geometric candidates the one whose per-vial medians rank like the nominal values (Spearman) is kept; (3) an affine transform fitted by matching the twin's simulated images at every TI or TE to the measured images; (4) a per-vial shift of up to 2 pixels. The vial ROI is a 6 mm-radius disc (vials are 20 mm across); a vial's value is the median of the pixel fits in it. 4 and 8 mm ROIs are reported as a sensitivity check.

**Results.** Simulated data: mean absolute error 2.5% for the T1 inclusions and 2.2% for the T2 inclusions (at most 5%), against 2.7% and 1.7% reported by the authors for their own analysis; pixel maps agree with the authors' maps of the same simulated data (r = 1.00 for both). Measured data:

| Inclusion | T1 nominal | T1 lfmrf | T1 published | T2 nominal | T2 lfmrf | T2 EPG (B1) | T2 published |
| --- | --- | --- | --- | --- | --- | --- | --- |
| #1 | 240 | 241 | 250 ± 13 | 50 | 67 | 76 (1.00) | 59 ± 5 |
| #2 | 240 | 224 | 251 ± 11 | 71 | 84 | 82 (0.94) | 80 ± 3 |
| #3 | 343 | 264 | 338 ± 19 | 100 | 110 | 109 (0.85) | 110 ± 4 |
| #4 | 343 | 309 | 327 ± 26 | 137 | 147 | 144 (0.83) | 148 ± 4 |
| #5 | 275 | 247 | 273 ± 22 | 200 | 210 | 200 (0.96) | 205 ± 5 |

(ms; published: mean ± SD over voxels, MRpro dictionary matching. Which of the two 343 ms inclusions the paper calls #3 is not stated; they are listed here in order of nominal T2.) The lfmrf T2 map agrees with the authors' T2 map of the same raw data pixel by pixel (r = 0.94, median ratio 0.99, values clipped by their fit excluded; 91% of these pixels are the fluid around the vials, and over the 95 vial pixels r = 0.99, median ratio 1.03); within the lfmrf ROIs their map gives 58, 83, 112, 151 and 203 ms, so the ROIs are on the right vials and the remaining differences come from the fits. For #1 the vial is about 4 pixels across and the value depends on the ROI (63/67/67 ms for 4/6/8 mm). The EPG fit does not remove the T2 overestimate. Measured T1 is close for #1 and #4 and 10-25% low for #2, #3 and #5. The inclusions appear in partitions 8 and 9, both with intermediate T1, while partitions 6, 7 and 10 read 140-160 ms (the surrounding fluid), which suggests through-plane partial volume as one possible cause. A two-compartment fit with six TIs was too poorly conditioned to test this. The published T1 values come from the same raw data and are closer to nominal, so partial volume alone does not explain the difference; the reason has not been found. The vial-finding method was refined in several steps while looking at the results, and the T1 values move by up to about 10% with the ROI size (4-8 mm), so they should be read with that uncertainty. The authors' measured T1 map (DICOM) could not be decoded, so a pixel comparison was not possible.

## 15. Limitations

Single-voxel model; ideal inversion pulse in the design study (the kit models a B1-scaled block inversion); slice profile modelled through the effective flip angle only; no B0 or undersampling effects; matched-SNR design comparisons across fields (SNR scaling added as a generic model in §11); interpolated 0.1 T and in vitro 1.5/3 T tissue values; optimizer tolerance of a few percent; the generic sinusoidal reference is not a specific published schedule; the scan kit has been tested in simulation only (§12); real scanner data so far only for the reference T1/T2 analysis, from another group's system and protocol (§14).

## References

- Ma D, et al. Magnetic resonance fingerprinting. *Nature* 2013;495:187–192.
- Jiang Y, et al. MR fingerprinting using fast imaging with steady state precession (FISP) with spiral readout. *Magn Reson Med* 2015;74:1621–1631.
- Weigel M. Extended phase graphs: dephasing, RF pulses, and echoes – pure and simple. *J Magn Reson Imaging* 2015;41:266–295.
- Zhao B, et al. Optimal experiment design for magnetic resonance fingerprinting: Cramér–Rao bound meets spin dynamics. *IEEE Trans Med Imaging* 2019;38:844–861.
- Lee PK, et al. Flexible and efficient optimization of quantitative sequences using automatic differentiation of Bloch simulations. *Magn Reson Med* 2019;82:1438–1451.
- Scope Crafts E, et al. An efficient approach to optimal experimental design for magnetic resonance fingerprinting with B-splines. *Magn Reson Med* 2022.
- O'Reilly T, Webb AG. In vivo T1 and T2 relaxation time maps of brain tissue, skeletal muscle, and lipid measured in healthy volunteers at 50 mT. *Magn Reson Med* 2022;87:884–895.
- Campbell-Washburn AE, et al. Feasibility of MR fingerprinting using a high-performance 0.55T MRI system. *ISMRM* 2020, abstract 0868.
- Stanisz GJ, et al. T1, T2 relaxation and magnetization transfer in tissue at 3T. *Magn Reson Med* 2005;54:507–512.
- Layton KJ, et al. Pulseq: a rapid and hardware-independent pulse sequence prototyping framework. *Magn Reson Med* 2017;77:1544–1552.
- Heesterbeek DGJ, Koolstra K, van Osch MJP, van Gijzen MB, Vos FM, Nagtegaal MA. Mitigating undersampling errors in MR fingerprinting by sequence optimization. *Magn Reson Med* 2023;89:2076–2087.
- Sarracanie M. Fast quantitative low-field magnetic resonance imaging with OPTIMUM — optimized magnetic resonance fingerprinting using a stationary steady-state Cartesian approach and accelerated acquisition schedules. *Invest Radiol* 2022 (PMID 34669651).
- Endres J, et al. Phase distribution graphs for fast, differentiable, and spatially encoded Bloch simulations of arbitrary MRI sequences. *Magn Reson Med* 2024;92:1189–1204.
- O'Reilly T, Börnert P, Liu H, Webb A, Koolstra K. 3D magnetic resonance fingerprinting on a low-field 50 mT point-of-care system prototype: evaluation of muscle and lipid relaxation time mapping and comparison with standard techniques. *MAGMA* 2023;36:499–512.
