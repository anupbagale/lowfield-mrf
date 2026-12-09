"""lfmrf: design MR fingerprinting sequences for low-field MRI.

Batched extended-phase-graph simulation of inversion-prepared MRF-FISP (single train or the
periodic steady state of a segmented acquisition), Cramer-Rao-bound precision, gradient-based
flip-angle optimization, dictionary matching, slice profiles, a digital brain phantom and Pulseq export.

The phantom scan kit lives in submodules: lfmrf.kit (write the .seq files), lfmrf.refseq (reference
sequences), lfmrf.analysis (analyse the scan), lfmrf.simulate (MRzero dry runs), lfmrf.hardware.
"""
from .tissues import TISSUES, SOURCES, CSF, FIELDS, field_tissues
from .epg import epg_fisp, epg_periodic, epg_segmented
from .bloch import bloch_isochromats
from .crb import crb, cost, efficiency
from .optimize import flips_from_ctrl, sinusoidal_schedule, optimize, optimize_periodic
from .dictionary import make_dictionary, match, b1_dictionary, refine
from .patterns import jiang2015_pattern
from .sliceprofile import SliceProfile, sinc_slice_profile, flat_profile, apply_profile
from .phantom import brain_phantom, phantom_maps, simulate_and_match
from .snr import relative_snr, local_exponent, scan_time_factor, voxel_edge_factor, equivalent_field
from .hardware import Hardware, PROFILES, get_hardware

__version__ = "0.6.0"

__all__ = ["TISSUES", "SOURCES", "CSF", "FIELDS", "field_tissues", "epg_fisp", "epg_periodic", "epg_segmented",
           "bloch_isochromats", "crb", "cost", "efficiency", "flips_from_ctrl", "sinusoidal_schedule",
           "optimize", "optimize_periodic", "make_dictionary", "match", "b1_dictionary", "refine", "jiang2015_pattern", "SliceProfile", "sinc_slice_profile", "flat_profile", "apply_profile", "brain_phantom", "phantom_maps",
           "simulate_and_match", "relative_snr", "local_exponent", "scan_time_factor",
           "voxel_edge_factor", "equivalent_field", "Hardware", "PROFILES", "get_hardware"]
