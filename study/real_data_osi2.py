"""Real 48 mT data: the reference T1/T2 fits of lfmrf.analysis on the open OSI2 ONE reference-system data.

Data: Herthum H, Schote D. OSI2ONE Low-field MRI Reference System Data. Zenodo (2026),
doi:10.5281/zenodo.21807140, CC BY 4.0. Download OSIIONE_Reference_System_Data_v1.zip and
Digital-Twin_CaliberMRI.zip from that record and unzip both into study/data/osi2/ (about 70 MB).

The scans are a 3D inversion-recovery TSE (6 TIs, 50-600 ms) and a 3D CPMG multi-echo spin echo
(14 echoes, 13 ms spacing) of the CaliberMRI low-field phantom at 48.5 mT. This script
1. reads the raw ISMRMRD data and the Pulseq files with lfmrf.analysis.load_ismrmrd,
2. fits T1 (three-parameter IR) and T2 (mono-exponential without the first echo, and the CPMG EPG model)
   pixel by pixel on the slice through the vials,
3. finds the vials by registering the phantom's digital twin (nominal T1/T2 per vial) to the fitted maps,
4. compares per-vial values with the nominal values and with the values published by the dataset's authors
   (MRpro dictionary matching; arXiv:2608.19062), and the T2 map pixel by pixel with theirs.

It runs the same analysis on the authors' simulated raw data of both sequences (the twin as object,
no distortion, no partial volume), which checks the fitting and the vial ROIs on their own.

Writes results/real_osi2.json and results/fig_real_osi2.png. About two minutes on Colab.
"""
import json
import os
import numpy as np
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lfmrf import analysis as A

ROOT = os.path.join(os.path.dirname(__file__), "data", "osi2")
SCANS = os.path.join(ROOT, "OSIIONE_Reference_System_Data_v1")
T1_DIR = os.path.join(SCANS, "2026-08-14-140826-tse_3d_T1-mapping_CaliberMRI")
T2_DIR = os.path.join(SCANS, "2026-07-09-165819-tse_3d_T2-mapping_CaliberMRI")
SIM_T1 = "2026-08-16_113205_simulation_tse_3d_T1-mapping_single_slice_CaliberMRI"
SIM_T2 = "2026-08-16_115832_simulation_tse_3d_T2-mapping_single_slice_CaliberMRI"
TWIN = os.path.join(ROOT, "Digital-Twin_CaliberMRI", "phantom_properties.npz")
FOV_MM = 200.0                            # both scans and the twin
ROI_RADIUS_MM = 6.0                       # vials are 20 mm across; stay clear of the wall

# values published by the dataset's authors for the five T1 and five T2 inclusions (arXiv:2608.19062,
# Results): mean (SD over voxels) in ms; identified here by the nominal values of the inclusions
PUBLISHED_T1 = {240: [(250, 13), (251, 11)], 343: [(338, 19), (327, 26)], 275: [(273, 22)]}
PUBLISHED_T2 = {50: (59, 5), 71: (80, 3), 100: (110, 4), 137: (148, 4), 200: (205, 5)}


def twin():
    d = np.load(TWIN)
    T1, T2, PD = d["T1_map"][..., 0] * 1e3, d["T2_map"][..., 0] * 1e3, d["PD_map"][..., 0]
    fov = float(d["FOV"][0]) * 1e3
    vials = []
    lab, n = ndimage.label((PD > 0) & ((np.abs(T1 - np.median(T1[PD > 0])) > 0.5) |
                                       (np.abs(T2 - np.median(T2[PD > 0])) > 0.5)))
    c = (np.arange(T1.shape[0]) - T1.shape[0] / 2 + 0.5) * fov / T1.shape[0]
    for i in range(1, n + 1):
        r = lab == i
        if r.sum() < 20:
            continue
        cy, cx = ndimage.center_of_mass(r)
        vials.append({"T1": float(np.median(T1[r])), "T2": float(np.median(T2[r])),
                      "centre_mm": [float(np.interp(cy, np.arange(len(c)), c)), float(np.interp(cx, np.arange(len(c)), c))]})
    return T1, T2, PD, fov, vials


def _to_grid(img, ang, flip, shift, n, order, scale=1.0):
    """Twin image -> measured n x n grid: optional transpose, rotation and scaling about the centre,
    resampling to n x n (same nominal field of view), then a shift in pixels."""
    base = img.T if flip else img
    r = ndimage.rotate(base, ang, reshape=False, order=order, mode="constant", cval=0)
    m = r.shape[0]
    z = n / m * scale                       # output pixel -> twin pixel mapping
    c_in, c_out = (m - 1) / 2, (n - 1) / 2
    out = ndimage.affine_transform(r, np.eye(2) / z, offset=c_in - c_out / z, output_shape=(n, n),
                                   order=order, mode="constant", cval=0)
    return np.roll(out, shift, (0, 1))


def vial_labels(vials, shape, fov, radius_mm=ROI_RADIUS_MM):
    """Twin-resolution label image: disc of ROI_RADIUS_MM around each vial centre (label i+1)."""
    px = fov / shape[0]
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    lab = np.zeros(shape, int)
    for i, v in enumerate(vials):
        cy = v["centre_mm"][0] / px + shape[0] / 2 - 0.5
        cx = v["centre_mm"][1] / px + shape[1] / 2 - 0.5
        lab[((yy - cy) ** 2 + (xx - cx) ** 2) <= (radius_mm / px) ** 2] = i + 1
    return lab


def _ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def register(mag, pmap, mask, twin_pd, labels, nominal, meas_stack, twin_stack):
    """Register the digital twin to one measured slice and return one ROI per vial.

    The phantom's images at 48 mT are visibly distorted (B0 inhomogeneity of about 1600 ppm over
    200 mm, gradient non-linearity), so a single rigid transform does not put every vial ROI on its vial.
    Three stages:
    1. Geometry: correlate the measured magnitude with the twin's proton-density map (vial walls are
       dark) over transpose x rotation (3 deg) x scale (0.80-1.05) x shift; keep 16 distinct candidates.
    2. Identity: the vial layout is nearly four-fold symmetric, so geometry alone cannot pick the right
       candidate. For each one, the Spearman correlation between the measured map's median in each
       vial ROI and the vial's nominal value decides.
    3. Affine refinement: the twin's simulated images at every TI (or TE) are matched to the measured
       images (summed normalized cross-correlation inside the phantom) over a full 2D affine transform,
       which absorbs the stretch and shear that the distortion causes.
    4. Local refinement: each vial ROI is moved by up to +-2 pixels to where the twin's simulated local
       patch (all contrasts) best matches the measured patch.
    Returns a dict describing the transform and one boolean ROI per vial.
    """
    from scipy.stats import spearmanr
    n = mag.shape[0]
    m = mag / np.percentile(mag, 99)
    gm = ndimage.binary_dilation(m > 0.25, iterations=2)
    cands = []
    for flip in (False, True):
        for ang in np.arange(0, 360, 3.0):
            for sc in (0.80, 0.85, 0.90, 0.95, 1.00, 1.05):
                lr = _to_grid(twin_pd, ang, flip, (0, 0), n, 1, sc)
                best = max(((_ncc(m[gm], np.roll(lr, (dy, dx), (0, 1))[gm]), (dy, dx))
                            for dy in range(-6, 7) for dx in range(-6, 7)), key=lambda t: t[0])
                cands.append((best[0], flip, ang, sc, best[1]))
    cands.sort(key=lambda t: -t[0])
    picked = []
    for c in cands:
        if all(c[1] != p[1] or min(abs(c[2] - p[2]), 360 - abs(c[2] - p[2])) >= 12 for p in picked):
            picked.append(c)
        if len(picked) == 16:
            break

    def medians(lab):
        return np.array([np.nanmedian(np.where(mask & (lab == i + 1), pmap, np.nan)) if (mask & (lab == i + 1)).any()
                         else np.nan for i in range(len(nominal))])
    best = None
    for cg, flip, ang, sc, (dy, dx) in picked:
        for a2 in (ang - 1.5, ang, ang + 1.5):
            for ddy in range(-1, 2):
                for ddx in range(-1, 2):
                    lab = _to_grid(labels, a2, flip, (dy + ddy, dx + ddx), n, 0, sc)
                    med = medians(lab)
                    ok = np.isfinite(med)
                    if ok.sum() < len(nominal) - 1:
                        continue
                    rho = spearmanr(med[ok], np.array(nominal)[ok])[0]
                    if best is None or rho > best[0]:
                        best = (rho, cg, flip, a2, sc, (dy + ddy, dx + ddx))
    rho, cg, flip, ang, sc, shift = best
    lab = _to_grid(labels, ang, flip, shift, n, 0, sc)

    # stage 3: affine refinement on the simulated image series
    from scipy.optimize import minimize
    m_tw = twin_stack.shape[1]
    rot = np.array([ndimage.rotate(t.T if flip else t, ang, reshape=False, order=1, mode="constant", cval=0)
                    for t in twin_stack])
    rot_lab = ndimage.rotate(labels.T if flip else labels, ang, reshape=False, order=0, mode="constant", cval=0)
    z = n / m_tw * sc
    c_in, c_out = (m_tw - 1) / 2, (n - 1) / 2
    meas = meas_stack / np.percentile(meas_stack, 99)

    def warp(img, prm, order):
        M = np.eye(2) / z + prm[:4].reshape(2, 2)
        off = c_in + prm[4:] - M @ (np.full(2, c_out) + np.array(shift))
        return ndimage.affine_transform(img, M, offset=off, output_shape=(n, n), order=order, mode="constant", cval=0)

    def cost(prm):
        return -np.mean([_ncc(meas[k][gm], warp(rot[k], prm, 1)[gm]) for k in range(len(rot))])
    c0 = -cost(np.zeros(6))
    res = minimize(cost, np.zeros(6), method="Powell", options={"xtol": 1e-3, "ftol": 1e-5, "maxfev": 3000})
    prm = res.x
    lab = warp(rot_lab.astype(float), prm, 0).round().astype(int)
    sims = np.array([warp(t, prm, 1) for t in rot])

    # stage 4: per-vial local refinement on a patch about 2.5 vial diameters wide
    half = int(np.ceil(25.0 / (FOV_MM / n)))
    moved = []
    rois = []
    for i in range(len(nominal)):
        r0 = lab == i + 1
        if not r0.any():
            rois.append(r0)
            moved.append([0, 0])
            continue
        cy, cx = (int(round(v)) for v in ndimage.center_of_mass(r0))
        ys = slice(max(cy - half, 0), min(cy + half + 1, n))
        xs = slice(max(cx - half, 0), min(cx + half + 1, n))
        sc_best = (-9, (0, 0))
        for ddy in range(-2, 3):
            for ddx in range(-2, 3):
                score = np.mean([_ncc(meas[k][ys, xs], np.roll(sims[k], (ddy, ddx), (0, 1))[ys, xs])
                                 for k in range(len(sims))]) - 0.01 * (ddy * ddy + ddx * ddx)
                if score > sc_best[0]:
                    sc_best = (score, (ddy, ddx))
        moved.append([int(v) for v in sc_best[1]])
        rois.append(mask & np.roll(r0, sc_best[1], (0, 1)))
    med = np.array([np.nanmedian(pmap[r]) if r.any() else np.nan for r in rois])
    ok = np.isfinite(med)
    rho2 = spearmanr(med[ok], np.array(nominal)[ok])[0]
    return {"flip": bool(flip), "angle_deg": float(ang), "scale": float(sc), "shift_px": [int(shift[0]), int(shift[1])],
            "corr_geometry": float(cg), "spearman_values_rigid": float(rho), "ncc_images_rigid": float(c0),
            "ncc_images_affine": float(-res.fun), "affine_delta": [float(v) for v in prm],
            "spearman_values_final": float(rho2), "local_moves_px": moved}, rois


def pick_slice(scan, fitter):
    """The partition through the vials: the one with the widest spread of fitted values inside the phantom."""
    if scan.images.ndim == 3:
        sl = scan
        zs = [None]
    else:
        nz = scan.images.shape[1]
        zs = range(nz // 4, 3 * nz // 4 + 1)
    best = None
    for z in zs:
        sl = scan if z is None else scan.slice(z)
        mag = A.magnitude_image(sl)
        mask = mag > 0.3 * np.percentile(mag, 99.5)
        m = np.full(mask.shape, np.nan)
        m[mask] = fitter(sl.images[:, mask])
        score = np.nanstd(np.log(np.clip(m[mask], 1, None)))
        if best is None or score > best[0]:
            best = (score, z, sl, m, mask)
    return best[1:]


def orient_like(ref, img, mask):
    """Return img in whichever of the 8 in-plane orientations correlates best with ref inside mask."""
    best = max(((np.corrcoef(ref[mask], f(img)[mask])[0, 1], k) for k, f in ORIENT.items()), key=lambda t: t[0])
    return ORIENT[best[1]](img), best[1], float(best[0])


ORIENT = {"id": lambda a: a, "flip_y": lambda a: a[::-1], "flip_x": lambda a: a[:, ::-1], "rot180": lambda a: a[::-1, ::-1],
          "T": lambda a: a.T, "T_flip_y": lambda a: a.T[::-1], "T_flip_x": lambda a: a.T[:, ::-1],
          "T_rot180": lambda a: a.T[::-1, ::-1]}


def analyse(ir, me, tw, their_t1=None, their_t2=None, roi_radius_mm=None):
    """Fit T1/T2 maps, register the twin, and extract per-vial values for one IR + one MESE data set.

    their_t1 / their_t2: the authors' maps of the same data (2D on the scan grid, or 3D (z, y, x)), in ms.
    """
    T1n, T2n, PD, fov, vials = tw
    TI, TE = np.array(ir.meta["TI_ms"]), np.array(me.meta["TE_ms"])
    z1, ir2, t1map, mask1 = pick_slice(ir, lambda s: A.fit_t1_ir(s, TI))
    z2, me2, t2map, mask2 = pick_slice(me, lambda s: A.fit_t2_mese(s, TE))

    labels = vial_labels(vials, PD.shape, fov, roi_radius_mm or ROI_RADIUS_MM)
    # the twin's images at the measured TIs and TEs (magnitude, ideal inversion, TE of the IR scan 10 ms)
    T1s, T2s = np.clip(T1n, 1, None), np.clip(T2n, 1, None)
    sim_ir = np.array([PD * np.abs(1 - 2 * np.exp(-ti / T1s)) * np.exp(-10.0 / T2s) for ti in TI])
    sim_me = np.array([PD * np.exp(-te / T2s) for te in TE])
    reg1, rois1 = register(A.magnitude_image(ir2), t1map, mask1 & np.isfinite(t1map), PD, labels,
                           [v["T1"] for v in vials], np.abs(ir2.images), sim_ir)
    reg2, rois2 = register(A.magnitude_image(me2), t2map, mask2 & np.isfinite(t2map), PD, labels,
                           [v["T2"] for v in vials], np.abs(me2.images), sim_me)

    out = {"slice_T1": z1, "slice_T2": z2, "registration_T1": reg1, "registration_T2": reg2,
           "maps": {"T1": t1map, "T2": t2map, "mask_T1": mask1, "mask_T2": mask2}, "rois_T1": rois1, "rois_T2": rois2}
    theirs = {}
    for key, their, ours, mask, z in (("T1", their_t1, t1map, mask1, z1), ("T2", their_t2, t2map, mask2, z2)):
        if their is None:
            continue
        their = np.asarray(their, float)
        if their.ndim == 3:
            their = their[z]
        ok = mask & np.isfinite(ours)
        their, orient, _ = orient_like(np.log(np.clip(np.nan_to_num(ours, nan=1), 1, None)), their, ok)
        lo, hi = np.min(their), np.max(their)
        both = ok & (their > lo) & (their < hi)       # leave out values the authors' fit clipped
        theirs[key] = their
        out[f"{key}_map_vs_theirs"] = {"orientation": orient, "pixels": int(both.sum()),
                                       "corr": float(np.corrcoef(ours[both], their[both])[0, 1]),
                                       "median_ratio": float(np.median(ours[both] / their[both])),
                                       "clip_range_ms": [float(lo), float(hi)]}
    out["theirs"] = theirs

    rows = []
    for v, r1, r2 in zip(vials, rois1, rois2):
        s1 = A.roi_signal(ir2, r1)                 # complex: the IR fit needs the sign
        s2 = np.abs(A.roi_signal(me2, r2))
        t2e, b1 = A.fit_t2_epg(s2, TE[0])
        row = {"nominal_T1": v["T1"], "nominal_T2": v["T2"], "adc_vial": bool(v["T1"] == 500),
               "centre_mm": v["centre_mm"], "n_px_T1": int(r1.sum()), "n_px_T2": int(r2.sum()),
               "T1": float(np.nanmedian(t1map[r1])), "T1_roi_signal": float(A.fit_t1_ir(s1, TI)),
               "T2": float(np.nanmedian(t2map[r2])), "T2_roi_signal": float(A.fit_t2_mese(s2, TE)),
               "T2_epg_roi_signal": float(t2e), "B1_epg": float(b1)}
        if "T1" in theirs:
            row["T1_theirs"] = float(np.median(theirs["T1"][r1]))
        if "T2" in theirs:
            row["T2_theirs"] = float(np.median(theirs["T2"][r2]))
        rows.append(row)
    out["vials"] = rows
    return out


def inclusions(rows):
    """The five T1 and five T2 inclusions of the paper, in its order (#1-#5), as lists of vial rows."""
    t1 = sorted([r for r in rows if not r["adc_vial"] and r["nominal_T1"] in (240, 275, 343)],
                key=lambda r: (r["nominal_T1"] != 240, r["nominal_T1"] != 343, r["nominal_T1"], r["nominal_T2"]))
    t1 = [r for r in t1 if r["nominal_T1"] == 240] + [r for r in t1 if r["nominal_T1"] == 343] + \
         [r for r in t1 if r["nominal_T1"] == 275]
    t2 = sorted([r for r in rows if not r["adc_vial"] and r["nominal_T2"] in PUBLISHED_T2], key=lambda r: r["nominal_T2"])
    return t1, t2


def published_t1(t1_rows):
    seen = {}
    out = []
    for r in t1_rows:
        k = int(r["nominal_T1"])
        out.append(PUBLISHED_T1[k][seen.get(k, 0)])
        seen[k] = seen.get(k, 0) + 1
    return out


def load(dirname):
    d = os.path.join(SCANS, dirname)
    return A.load_ismrmrd(os.path.join(d, "ismrmrd_data.h5"), os.path.join(d, "sequence.seq")), d


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items() if k not in ("maps", "rois_T1", "rois_T2", "theirs")}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def report(name, res):
    print(f"\n=== {name}: slices T1 z={res['slice_T1']}, T2 z={res['slice_T2']}")
    for k in ("T1", "T2"):
        r = res[f"registration_{k}"]
        print(f"  registration {k}: rotation {r['angle_deg']:.1f} deg, scale {r['scale']:.2f}, image NCC "
              f"{r['ncc_images_rigid']:.2f} -> {r['ncc_images_affine']:.2f}, Spearman(vial values) {r['spearman_values_final']:.2f}")
        if f"{k}_map_vs_theirs" in res:
            c = res[f"{k}_map_vs_theirs"]
            print(f"  {k} map vs authors' map ({c['orientation']}): r = {c['corr']:.3f}, median ratio "
                  f"{c['median_ratio']:.3f}, {c['pixels']} pixels")
    t1, t2 = inclusions(res["vials"])
    print("  T1 inclusions #1-#5 (ms): nominal | lfmrf | authors' map | published")
    for i, (r, p) in enumerate(zip(t1, published_t1(t1))):
        th = f"{r['T1_theirs']:5.0f}" if "T1_theirs" in r else "    -"
        print(f"   #{i + 1} {r['nominal_T1']:4.0f} | {r['T1']:5.0f} | {th} | {p[0]} ({p[1]})")
    print("  T2 inclusions #1-#5 (ms): nominal | lfmrf | lfmrf EPG (B1) | authors' map | published")
    for i, r in enumerate(t2):
        p = PUBLISHED_T2[int(r["nominal_T2"])]
        th = f"{r['T2_theirs']:5.0f}" if "T2_theirs" in r else "    -"
        print(f"   #{i + 1} {r['nominal_T2']:4.0f} | {r['T2']:5.0f} | {r['T2_epg_roi_signal']:5.0f} ({r['B1_epg']:.2f}) | {th} | {p[0]} ({p[1]})")


def errors(t1, t2, key1="T1", key2="T2"):
    e1 = [100 * (r[key1] - r["nominal_T1"]) / r["nominal_T1"] for r in t1]
    e2 = [100 * (r[key2] - r["nominal_T2"]) / r["nominal_T2"] for r in t2]
    return e1, e2


def main():
    import nibabel as nib
    import pydicom
    tw = twin()
    res_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(res_dir, exist_ok=True)

    # simulated raw data (same sequences, the twin as object) with the authors' maps of it
    ir_s, d1 = load(SIM_T1)
    me_s, d2 = load(SIM_T2)
    sim = analyse(ir_s, me_s, tw, nib.load(os.path.join(d1, "t1_map.nii")).get_fdata()[..., 0],
                  nib.load(os.path.join(d2, "t2_map.nii")).get_fdata()[..., 0])
    # measured raw data; the authors' T2 map is a DICOM in 0.1 ms units (their T1 map DICOM is not readable)
    ir_m, _ = load(os.path.basename(T1_DIR))
    me_m, d2 = load(os.path.basename(T2_DIR))
    their_t2 = pydicom.dcmread(os.path.join(d2, "t2_map.dcm")).pixel_array.astype(float).transpose(0, 2, 1) / 10
    real = analyse(ir_m, me_m, tw, None, their_t2)

    report("simulated data", sim)
    report("measured data (48.5 mT)", real)
    summary = {}
    for name, res in (("simulated", sim), ("measured", real)):
        t1, t2 = inclusions(res["vials"])
        e1, e2 = errors(t1, t2)
        summary[name] = {"T1_mean_abs_error_pct": float(np.mean(np.abs(e1))), "T1_errors_pct": e1,
                         "T2_mean_error_pct": float(np.mean(e2)), "T2_errors_pct": e2}
        print(f"  {name}: T1 inclusions mean |error| {np.mean(np.abs(e1)):.1f}% "
              f"({', '.join(f'{v:+.0f}' for v in e1)}); T2 inclusions mean error {np.mean(e2):+.1f}% "
              f"({', '.join(f'{v:+.0f}' for v in e2)})")
    pub_t1 = [p[0] for p in published_t1(inclusions(real["vials"])[0])]
    nom_t1 = [r["nominal_T1"] for r in inclusions(real["vials"])[0]]
    pub_t2 = [PUBLISHED_T2[k][0] for k in sorted(PUBLISHED_T2)]
    summary["published"] = {"T1_mean_abs_error_pct": float(np.mean([abs(p - n) / n * 100 for p, n in zip(pub_t1, nom_t1)])),
                            "T2_mean_error_pct": float(np.mean([(p - n) / n * 100 for p, n in zip(pub_t2, sorted(PUBLISHED_T2))]))}
    print(f"  published (recomputed from their table): T1 mean |error| {summary['published']['T1_mean_abs_error_pct']:.1f}%, "
          f"T2 mean error {summary['published']['T2_mean_error_pct']:+.1f}%")
    # sensitivity of the measured inclusion values to the ROI size (partial volume with walls and background)
    summary["roi_radius_sensitivity_measured"] = {}
    for rad in (4.0, ROI_RADIUS_MM, 8.0):
        res = real if rad == ROI_RADIUS_MM else analyse(ir_m, me_m, tw, roi_radius_mm=rad)
        t1, t2 = inclusions(res["vials"])
        summary["roi_radius_sensitivity_measured"][f"{rad:.0f} mm"] = {
            "T1": [round(r["T1"], 1) for r in t1], "T2": [round(r["T2"], 1) for r in t2],
            "pixels_T1": [r["n_px_T1"] for r in t1], "pixels_T2": [r["n_px_T2"] for r in t2]}
        print(f"  ROI radius {rad:.0f} mm: T1 {[round(r['T1']) for r in t1]}, T2 {[round(r['T2']) for r in t2]}")
    # through-plane check: the inclusions' T1 in the partitions next to the one analysed
    zc = real["slice_T1"]
    TI = np.array(ir_m.meta["TI_ms"])
    t1_rows = inclusions(real["vials"])[0]
    summary["T1_by_partition_measured"] = {}
    for z in range(zc - 2, zc + 3):
        sl = ir_m.slice(z)
        summary["T1_by_partition_measured"][str(z)] = [
            round(float(np.median(A.fit_t1_ir(sl.images[:, real["rois_T1"][real["vials"].index(r)]], TI))), 1)
            for r in t1_rows]
    print(f"  T1 inclusions by partition: {summary['T1_by_partition_measured']}")
    json.dump({"data": "Herthum & Schote 2026, doi:10.5281/zenodo.21807140 (CC BY 4.0)",
               "simulated": jsonable(sim), "measured": jsonable(real), "summary": summary,
               "published_T1": {str(k): v for k, v in PUBLISHED_T1.items()},
               "published_T2": {str(k): v for k, v in PUBLISHED_T2.items()}},
              open(os.path.join(res_dir, "real_osi2.json"), "w"), indent=1)
    figure(sim, real, os.path.join(res_dir, "fig_real_osi2.png"))


def figure(sim, real, path):
    fig = plt.figure(figsize=(17, 9))
    gs = fig.add_gridspec(2, 4, hspace=0.35, wspace=0.5)
    vials = real["vials"]
    for j, (key, vmax, cmap) in enumerate((("T1", 600, "magma"), ("T2", 260, "viridis"))):
        ax = fig.add_subplot(gs[0, j])
        m = real["maps"][key]
        im = ax.imshow(m, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
        t1, t2 = inclusions(vials)
        sel = t1 if key == "T1" else t2
        for v, r in zip(vials, real[f"rois_{key}"]):
            if not r.any():
                continue
            hit = v in sel
            ax.contour(r, levels=[0.5], colors="w" if hit else "0.55", linewidths=1.3 if hit else 0.6)
            if hit:
                cy, cx = ndimage.center_of_mass(r)
                ax.text(cx, cy - 2.6, f"#{sel.index(v) + 1}", color="w", fontsize=8, ha="center", va="center")
        ax.set_title(f"lfmrf {key} map (ms), measured, partition {real[f'slice_{key}']}", fontsize=10)
        ax.set_xticks([]), ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046)
    for j, (res, key, label) in enumerate(((real, "T2", "measured T2"), (sim, "T1", "simulated T1"))):
        ax = fig.add_subplot(gs[0, 2 + j])
        ours, their = res["maps"][key], res["theirs"][key]
        c = res[f"{key}_map_vs_theirs"]
        lo, hi = c["clip_range_ms"]
        ok = res["maps"][f"mask_{key}"] & np.isfinite(ours) & (their > lo) & (their < hi)
        ax.plot(their[ok], ours[ok], ".", ms=3, alpha=0.4, color="#2471a3")
        top = 300 if key == "T2" else 600
        ax.plot([0, top], [0, top], "k:", lw=0.8)
        ax.set_xlim(0, top), ax.set_ylim(0, top)
        ax.set_xlabel(f"authors' {key} (MRpro), ms")
        ax.set_ylabel(f"lfmrf {key}, ms")
        ax.set_title(f"{label}, same raw data: r = {c['corr']:.2f}", fontsize=10)
    t1r, t2r = inclusions(real["vials"])
    t1s, t2s = inclusions(sim["vials"])
    ax = fig.add_subplot(gs[1, :2])
    x = np.arange(len(t1r))
    w = 0.2
    ax.bar(x - 1.5 * w, [r["nominal_T1"] for r in t1r], w, color="0.4", label="nominal (phantom)")
    ax.bar(x - 0.5 * w, [r["T1"] for r in t1s], w, color="#f5b041", label="lfmrf, simulated data")
    pub = published_t1(t1r)
    ax.bar(x + 0.5 * w, [p[0] for p in pub], w, yerr=[p[1] for p in pub], color="#2471a3", capsize=2,
           label="published, measured (MRpro)")
    ax.bar(x + 1.5 * w, [r["T1"] for r in t1r], w, color="#c0392b", label="lfmrf, measured")
    ax.set_xticks(x, [f"#{i + 1}\n{r['nominal_T1']:.0f}" for i, r in enumerate(t1r)])
    ax.set_ylabel("T1 (ms)")
    ax.set_title("T1 inclusions (nominal T1 below; #3/#4 in nominal-T2 order)", fontsize=10)
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    ax.set_ylim(0, 480)
    ax = fig.add_subplot(gs[1, 2:])
    x = np.arange(len(t2r))
    w = 0.16
    pub = [PUBLISHED_T2[int(r["nominal_T2"])] for r in t2r]
    ax.bar(x - 2 * w, [r["nominal_T2"] for r in t2r], w, color="0.4", label="nominal (phantom)")
    ax.bar(x - w, [r["T2"] for r in t2s], w, color="#f5b041", label="lfmrf, simulated data")
    ax.bar(x, [p[0] for p in pub], w, yerr=[p[1] for p in pub], color="#2471a3", capsize=2, label="published, measured (MRpro)")
    ax.bar(x + w, [r["T2"] for r in t2r], w, color="#c0392b", label="lfmrf, measured")
    ax.bar(x + 2 * w, [r["T2_epg_roi_signal"] for r in t2r], w, color="#e59866", label="lfmrf CPMG-EPG, measured")
    ax.set_xticks(x, [f"#{i + 1}\n{r['nominal_T2']:.0f}" for i, r in enumerate(t2r)])
    ax.set_ylabel("T2 (ms)")
    ax.set_title("T2 inclusions (nominal T2 below)", fontsize=10)
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    ax.set_ylim(0, 300)
    fig.suptitle("lfmrf on open 48.5 mT data: OSI\u00b2 ONE reference system, CaliberMRI low-field phantom "
                 "(data: Herthum & Schote 2026, CC BY 4.0)", fontsize=12)
    fig.savefig(path, dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    main()
