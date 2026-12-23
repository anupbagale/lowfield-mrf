"""Scanner hardware profiles used when writing Pulseq files.

A profile holds the limits that decide whether a sequence can run: field strength, gradient
amplitude and slew rate, and the RF/ADC dead times. Home-built low-field scanners differ a lot,
so the built-in profiles are starting points. Before scanning, replace them with the values of
the actual system, either with ``get_hardware("halbach-50mT", max_grad=...)`` or with your own
``Hardware(...)``.
"""
from dataclasses import dataclass, replace

GAMMA_HZ_PER_T = 42.577478e6


@dataclass(frozen=True)
class Hardware:
    """Scanner limits. Field in T, gradients in mT/m, slew rate in T/m/s, times in s."""
    name: str
    B0: float
    max_grad: float
    max_slew: float
    rf_dead_time: float = 100e-6
    rf_ringdown_time: float = 30e-6
    adc_dead_time: float = 10e-6
    description: str = ""

    @property
    def larmor_hz(self):
        return GAMMA_HZ_PER_T * self.B0

    def opts(self):
        """The matching pypulseq.Opts object."""
        from .pulseq import _pp
        pp = _pp()
        return pp.Opts(max_grad=self.max_grad, grad_unit="mT/m", max_slew=self.max_slew, slew_unit="T/m/s",
                       rf_ringdown_time=self.rf_ringdown_time, rf_dead_time=self.rf_dead_time,
                       adc_dead_time=self.adc_dead_time, B0=self.B0)


PROFILES = {
    "default": Hardware(
        "default", B0=0.05, max_grad=15.0, max_slew=20.0,
        description="The limits used for the main study (notebooks 02-08)."),
    "halbach-50mT": Hardware(
        "halbach-50mT", B0=0.05, max_grad=5.0, max_slew=10.0, rf_dead_time=100e-6, rf_ringdown_time=100e-6,
        description=("Conservative, illustrative limits for a home-built 50 mT Halbach scanner: weak gradients "
                     "and a long coil ring-down. Not the specification of any particular system; replace "
                     "with your scanner's values.")),
    "osi2one-48mT": Hardware(
        "osi2one-48mT", B0=0.0485, max_grad=6.0, max_slew=25.0, rf_dead_time=20e-6, rf_ringdown_time=30e-6,
        adc_dead_time=0.0,
        description=("OSI2 ONE open-source reference system (PTB Berlin; Herthum & Schote 2026, "
                     "doi:10.5281/zenodo.21807140): 48.5 mT, Nexus console running Pulseq. max_grad is "
                     "conservative: coil efficiency 0.39-0.52 mT/m/A (calculated / console setting) times the 15 A amplifiers gives 5.9-7.8 mT/m; "
                     "the published Pulseq files use a 14.8 mT/m system limit. Slew rate and RF timing are "
                     "the values in the published sequence metadata.")),
}


def get_hardware(profile="default", **overrides):
    """Return a Hardware profile by name (or pass one through), with optional field overrides.

    Example: ``get_hardware("halbach-50mT", B0=0.047, max_grad=8.0)``.
    """
    hw = profile if isinstance(profile, Hardware) else PROFILES.get(profile)
    if hw is None:
        raise ValueError(f"unknown hardware profile {profile!r}; choose one of {sorted(PROFILES)}")
    return replace(hw, **overrides) if overrides else hw
