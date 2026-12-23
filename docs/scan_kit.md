# Phantom scan kit

This kit lets a group with a low-field scanner test the optimized 50 mT MRF protocol on a phantom in
about 20 minutes of scan time. It contains four Pulseq sequences, a description of the phantom, and the
code that turns the raw data into T1/T2 values and compares them with standard reference methods.

**Nothing here has been run on a real scanner yet.** The whole chain has been checked with an
independent simulator (MRzero, see [Dry run](#dry-run)). If you would like to try it, please open an
issue or write to the author; the scan data and results would be credited to you.

## Contents

Ready-made kits are in [`kit/default/`](../kit/default), [`kit/halbach-50mT/`](../kit/halbach-50mT) and [`kit/osi2one-48mT/`](../kit/osi2one-48mT).

| File | Purpose | Time |
| --- | --- | --- |
| `mrf_block.seq` | The optimized MRF train (100 pulses, TR 10 ms, recovery 0.78 s), non-selective block pulses. **Main experiment.** | 2.4 min |
| `mrf_sinc.seq` | The same train with slice-selective sinc pulses (8 mm). Tests the slice-profile model of notebook 06. Optional. | 2.4–2.9 min |
| `ir_se.seq` | Reference T1: inversion recovery spin echo, 6 TIs from 50 to 1600 ms | 13 min |
| `mese.seq` | Reference T2: multi-echo spin echo, 32 echoes, 10 ms spacing | 1.6 min |
| `*.json` | Parameters and the label (k-space line, contrast) of every ADC event | |
| `SCAN_PROTOCOL.md` | Scan times and the hardware limits the files were made for | |

All sequences are 2D Cartesian, field of view 220 mm, with an inversion pulse (MRF, IR) and fixed
recovery delays, so every repetition starts from a defined state. The block-pulse sequences have no
slice selection: the image is a projection along z, which is ideal for a phantom of parallel tubes and
avoids the slice-selection gradients that weak home-built gradient coils may not reach.

## Hardware profiles

Home-built low-field systems differ a lot, so the kit is generated for a set of limits:

| Profile | B0 | Max gradient | Max slew | RF dead / ring-down |
| --- | --- | --- | --- | --- |
| `default` | 50 mT | 15 mT/m | 20 T/m/s | 100 / 30 us |
| `halbach-50mT` | 50 mT | 5 mT/m | 10 T/m/s | 100 / 100 us |
| `osi2one-48mT` | 48.5 mT | 6 mT/m | 25 T/m/s | 20 / 30 us |

`halbach-50mT` is a deliberately conservative example, **not the specification of any real scanner**. `osi2one-48mT` follows the published OSI² ONE reference system (PTB Berlin; data and sequence metadata at doi:10.5281/zenodo.21807140), whose Nexus console runs Pulseq; its gradient limit is set conservatively from the coil efficiency and the 15 A amplifiers, below the 14.8 mT/m system limit in the published sequence files. Its sinc variant needs a 2.2 ms pulse and a 10.5 ms TR. Notebook 11 runs this project's reference T1/T2 analysis on that system's open data.
Please regenerate the kit with your own numbers:

```bash
pip install "lowfield-mrf[kit] @ git+https://github.com/anupbagale/lowfield-mrf"
lfmrf kit --hardware halbach-50mT --b0 0.047 --max-grad 8 --max-slew 15 --rf-ringdown 150 --out my_kit
```

or in Python with `lfmrf.kit.make_kit("my_kit", hardware=lfmrf.get_hardware("halbach-50mT", max_grad=8))`.
If the sinc pulse cannot select an 8 mm slice with your gradients, the kit lengthens the pulse (and, if
needed, the TR) and says so in `SCAN_PROTOCOL.md`; the analysis always uses the real timing.

## Phantom

Six tubes (about 20 mm diameter, at least 10 cm long) arranged on a ring of about 55 mm radius, lying
along z (perpendicular to the image plane). Suggested target values at 50 mT:

| Tube | T1 (ms) | T2 (ms) | Why |
| --- | --- | --- | --- |
| 1 | 150 | 50 | short end |
| 2 | 275 | 100 | white matter at 50 mT |
| 3 | 330 | 100 | grey matter at 50 mT |
| 4 | 500 | 150 | |
| 5 | 800 | 250 | |
| 6 | 1200 | 400 | long end |

The exact values do not matter, because the reference sequences measure them. Water doped with a
paramagnetic salt (NiCl2 or MnCl2) and/or agarose is the usual recipe; MnCl2 and agarose shorten T2 more
than T1. Relaxivities depend on the field, so concentrations from high-field recipes will not give these
values at 50 mT; aim for the spread, not the numbers. Any existing relaxometry phantom also works.

## Scanning

1. Place the phantom with the tubes along z, centred in the field of view.
2. Set the centre frequency and calibrate the RF power so that the 90-degree block pulse (0.3 ms) is
   correct. Small errors are fine: the MRF analysis estimates B1, and the references are insensitive to it.
3. Run `ir_se.seq`, `mese.seq`, `mrf_block.seq` and, if possible, `mrf_sinc.seq`. Order does not matter.
4. Save the raw data of each run as recorded (all ADC events in playing order, all coils).

## What to send back

For each sequence: the raw complex data (.npy, .npz or .mat; shape `(n_adc, n_samples)` or
`(n_coils, n_adc, n_samples)`), the readout oversampling factor if any, the actual Larmor frequency, the
room temperature, and any change made to the files. The `.json` files describe the data layout, so the
data need no reordering.

## Analysis

```python
from lfmrf import analysis as A
ir   = A.load_scan("kit/default/ir_se.json", "ir_raw.npy")
mese = A.load_scan("kit/default/mese.json", "mese_raw.npy")
mrf  = A.load_scan("kit/default/mrf_block.json", "mrf_raw.npy")
result = A.compare(ir, mese, mrf)
print(A.format_table(result))
```

`load_scan` sorts the data into k-space with the labels in the `.json` file, crops readout oversampling,
reconstructs (2D FFT), combines coils, and finds the tubes as connected bright regions. `compare` fits
T1 from the IR data (S = A + B exp(-TI/T1), valid for any inversion efficiency), T2 from the multi-echo
data (mono-exponential, first echo skipped), and matches the MRF data to a dictionary with B1 as a third
dimension and the segmented steady state described in [method.md](method.md#12-phantom-scan-kit). For
`mrf_sinc`, the dictionary also includes the slice profile.

## Dry run

`study/dry_run.py` simulates all four `.seq` files with [MRzero](https://github.com/MRsources/MRzero-Core),
an open-source simulator that reads Pulseq files and shares no code with lfmrf, and runs the analysis
above. Notebook 09 shows the results. Two things the dry run caught were fixed before release (see the
changelog for 0.6.0):

- the original steady-state model ignored longitudinal magnetization that the FISP gradients modulate in
  space and that survives from one train to the next; this biased the T1 of the 1200 ms tube by 6% (800 ms tube: 3%; brain-like tubes: under 0.5%);
- without a spoiled saturation pulse after the readout, the IR reference was biased for long T1 when the
  flip angles were off.

A dry run checks the sequence files and the analysis code; it cannot replace a scan. The real scanner
adds what no simulation here contains: eddy currents, gradient non-linearity, coil ringing, B0 drift
and a real RF chain.
