"""
What sets this mission apart from the others: its name and the quiet levels of its instruments. Everything else the apps
share is in the package sunearthlab; the data products are in tracers_data.py.
"""

import numpy as np

from sunearthlab import Mission, use_mission
from sunearthlab.physics import noise_spectrum

from tracers_data import craft

MISSION = Mission(
    name="TRACERS",
    app_name="TRACERS Turbulence Lab",
    url="https://tracers-turbulence-lab.streamlit.app",
    repository="https://github.com/dwojcik1/tracers-turbulence-lab",
    spacecraft=craft,
    pi="D. Miles",
    pi_affiliation="University of Iowa",
    example_time="2025-12-22 20:12:00",
    no_data_hint=("Choose another pass or day. What Exists on the Load Data page lists the passes of a day and the instruments "
                 "with data on it; an instrument can still be off during a single pass."),
)
use_mission(MISSION)


# Level of one component in quiet intervals, per sqrt(Hz): pT for MAG and MSC, µV/m for EFI. Measured for this app in
# the public data of TRACERS 2: the 5th percentile of short spectra from December 2025 to August 2026 (MAG: two days,
# MSC: three 6 h intervals, EFI: two), times 2 for the scatter of a spectrum averaged over three windows. It agrees
# within about 20 % between the dates.
INSTRUMENT_NOISE = {
    'MAG': [((0.5, 115.0), (1.0, 65.0), (2.0, 54.0), (3.0, 44.0), (5.0, 38.0), (8.0, 34.0))],
    'MSC': [((4.0, 17.5), (8.0, 2.7), (16.0, 1.4), (20.0, 1.25), (30.0, 0.9), (40.0, 0.65), (80.0, 0.36), (150.0, 0.23),
            (300.0, 0.14), (500.0, 0.11), (700.0, 0.11), (900.0, 0.13), (1000.0, 0.15))],
    'EFI': [((8.0, 22.0), (16.0, 5.3), (20.0, 3.3), (30.0, 2.4), (40.0, 1.8), (80.0, 1.1), (150.0, 1.05), (300.0, 0.9),
            (500.0, 0.9), (700.0, 1.0), (1000.0, 1.2))]}


def noise_of(instrument: str, f: np.ndarray, components: int = 1):
    """Quiet level of an instrument as a PSD, in nT²/Hz or (mV/m)²/Hz, for a variable summed over components, or None. NaN
    outside the measured frequencies."""
    return noise_spectrum(INSTRUMENT_NOISE.get(instrument), f, components, extend=False)
