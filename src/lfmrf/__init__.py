"""lfmrf: design MR fingerprinting sequences for low-field MRI.

Batched extended-phase-graph simulation of inversion-prepared MRF-FISP (single train or the
periodic steady state of a segmented acquisition), Cramer-Rao-bound precision, gradient-based
flip-angle optimization, dictionary matching, a digital brain phantom and Pulseq export.
"""
from .tissues import TISSUES, SOURCES, CSF, FIELDS, field_tissues
from .epg import epg_fisp, epg_periodic
from .bloch import bloch_isochromats
from .crb import crb, cost, efficiency
from .optimize import flips_from_ctrl, sinusoidal_schedule, optimize, optimize_periodic
from .dictionary import make_dictionary, match
from .patterns import jiang2015_pattern
from .phantom import brain_phantom, phantom_maps, simulate_and_match

__version__ = "0.2.0"

__all__ = ["TISSUES", "SOURCES", "CSF", "FIELDS", "field_tissues", "epg_fisp", "epg_periodic",
           "bloch_isochromats", "crb", "cost", "efficiency", "flips_from_ctrl", "sinusoidal_schedule",
           "optimize", "optimize_periodic", "make_dictionary", "match", "jiang2015_pattern", "brain_phantom", "phantom_maps",
           "simulate_and_match"]
