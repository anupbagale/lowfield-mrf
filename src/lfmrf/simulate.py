"""A digital tube phantom and an MRzero wrapper for dry runs of the scan kit.

MRzero (https://github.com/MRsources/MRzero-Core, ``pip install MRzeroCore``) is an independent,
open-source MRI simulator that reads Pulseq files. Simulating the kit's .seq files with it checks the
whole chain (sequence file -> raw data -> reconstruction -> fits) with a simulator that shares no code
with lfmrf's EPG model. A dry run is a simulation, not a measurement.
"""
import numpy as np

# Target relaxation times (T1, T2 in ms) for a 50 mT test phantom: around the white and grey matter
# values at 50 mT (O'Reilly & Webb 2022: WM 275/102, GM 327/102) and spread out on both sides.
TUBES_50MT = ((150.0, 50.0), (275.0, 100.0), (330.0, 100.0), (500.0, 150.0), (800.0, 250.0), (1200.0, 400.0))


def tube_phantom(n=110, fov=0.22, tubes=TUBES_50MT, ring_radius_mm=55.0, tube_diameter_mm=22.0,
                 b0_hz=0.0, b1=1.0):
    """Maps of a phantom with tubes on a ring, seen end-on (tubes run along z).

    b0_hz: peak off-resonance (Hz) of a smooth quadratic field over the ring (0 = perfect shim).
    b1:    transmit scaling at the centre; a linear gradient of +-5% across the field of view is added
           when b1 != 1, so tubes see slightly different values.
    Returns a dict of (n, n) arrays indexed [ix, iy] with "PD", "T1", "T2" (ms), "B0" (Hz), "B1",
    plus "centres_mm" (list of (x, y)), "tubes" and "voxel_mm".
    """
    vox = fov * 1e3 / n
    c = (np.arange(n) - n // 2) * vox
    X, Y = np.meshgrid(c, c, indexing="ij")
    PD, T1, T2 = np.zeros((n, n)), np.ones((n, n)), np.ones((n, n))
    centres = []
    for k, (t1, t2) in enumerate(tubes):
        ang = 2 * np.pi * k / len(tubes)
        cx, cy = ring_radius_mm * np.cos(ang), ring_radius_mm * np.sin(ang)
        m = (X - cx) ** 2 + (Y - cy) ** 2 <= (tube_diameter_mm / 2) ** 2
        PD[m], T1[m], T2[m] = 1.0, t1, t2
        centres.append((cx, cy))
    r2 = (X ** 2 + Y ** 2) / (ring_radius_mm + tube_diameter_mm / 2) ** 2
    B0 = b0_hz * (r2 - 0.5) * 2 + 0.3 * b0_hz * X / (ring_radius_mm + tube_diameter_mm / 2)
    B1 = np.full((n, n), float(b1)) * (1 + (0.05 * X / X.max() if b1 != 1 else 0))
    return {"PD": PD, "T1": T1, "T2": T2, "B0": B0, "B1": B1, "centres_mm": centres, "tubes": list(tubes),
            "voxel_mm": vox}


def simulate_mrzero(seq_file, phantom, Nx, noise=0.0, seed=0, t2dash_ms=100.0, max_state_count=300,
                    min_state_mag=1e-5, min_signal=1e-4):
    """Simulate a .seq file on a phantom from tube_phantom with MRzero.

    Returns raw data (n_adc, Nx) complex, in playing order, with complex Gaussian noise of standard
    deviation `noise` per sample (real and imaginary parts each noise/sqrt(2)).
    max_state_count, min_state_mag and min_signal control which magnetization pathways MRzero keeps;
    min_signal is passed as min_emitted_signal and min_latent_signal. MRzero's defaults (200, 1e-4,
    0.01) drop pathways that change long MRF trains by 1-3%. The defaults here agree with the EPG model
    to about 1% and need about 2-3 minutes and 5-6 GB of memory for the kit's MRF sequence (more
    pathways survive when the phantom has B0 offsets); (500, 1e-6, 1e-4) reaches 0.1-0.6% without B0.
    """
    import torch
    try:
        import MRzeroCore as mr0
    except ImportError as e:  # pragma: no cover
        raise ImportError("dry runs need MRzero: pip install MRzeroCore") from e
    n = phantom["PD"].shape[0]
    vox = phantom["voxel_mm"]
    as3 = lambda a: torch.as_tensor(np.asarray(a, float)[..., None])
    affine = torch.eye(4, dtype=torch.float32)
    affine[0, 0] = affine[1, 1] = vox
    affine[2, 2] = 10.0
    affine[0, 3] = affine[1, 3] = -(n // 2) * vox
    zeros = np.zeros_like(phantom["PD"])
    ph = mr0.VoxelGridPhantom(as3(phantom["PD"]), as3(phantom["T1"] / 1e3), as3(phantom["T2"] / 1e3),
                              as3(np.full_like(zeros, t2dash_ms / 1e3)), as3(zeros), as3(phantom["B0"]),
                              as3(phantom["B1"])[None], torch.ones(1, n, n, 1, dtype=torch.complex64), affine)
    old_dtype = torch.get_default_dtype()          # MRzero works in single precision throughout
    torch.set_default_dtype(torch.float32)
    try:
        data = ph.build()
        seq = mr0.Sequence.import_file(str(seq_file))
        graph = mr0.compute_graph(seq, data, max_state_count, min_state_mag)
        sig = mr0.execute_graph(graph, seq, data, min_emitted_signal=min_signal, min_latent_signal=min_signal,
                                print_progress=False)[:, 0].numpy().astype(complex)
    finally:
        torch.set_default_dtype(old_dtype)
    raw = sig.reshape(-1, Nx)
    if noise > 0:
        rng = np.random.default_rng(seed)
        raw = raw + noise / np.sqrt(2) * (rng.standard_normal(raw.shape) + 1j * rng.standard_normal(raw.shape))
    return raw
