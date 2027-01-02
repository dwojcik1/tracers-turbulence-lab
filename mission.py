"""
The TRACERS mission as the shared pages see it: names, instruments, servers, pages and where the data come from. The code the
apps share is in the package sunearthlab; the data products and their loader are in tracers_data.py.
"""

from sunearthlab import Instrument, Mission, use_mission
from sunearthlab.sources import NAMES

from session.field import SPACECRAFT_KMS, gyro_marks, marks_note, model_field
from session.positions import known_place
from session.request import TracersRequests
from spectrum import NOISE
from tracers_data import INSTRUMENTS, MISSION_START, craft, product_label
from ui.dial import CRAFT_COLORS
from ui.mission_info import view_mission_modal
from ui.notice import show_notice
from ui.orbit_form import render_orbit_form
from ui.request_form import form_defaults, render_request_form
from views.location import render_context_page
from views.overview import render_overview
from views.plasma import render_plasma_page


def _describe(df) -> tuple:
    a = df.attrs
    inst, where = a.get('inst'), a.get('source')
    product = product_label(inst, a.get('product', '')) if inst in INSTRUMENTS else ''
    product = product if product.startswith('ROI') else product[:1].lower() + product[1:]
    return (", ".join(x for x in (a.get('instrument', ''), product, f"level {a['level']}" if a.get('level') else '') if x),
            f"from {NAMES[where]}" if where else '')


def _sensor(**about) -> Instrument:
    """Particles and derived quantities have no time series whose correlation time would mean anything."""
    return Instrument(noise_beyond=False, **{'correlation': False, **about})


MISSION = Mission(
    name="TRACERS",
    app_name="TRACERS Turbulence Lab",
    url="https://tracers-turbulence-lab.streamlit.app",
    repository="https://github.com/dwojcik1/tracers-turbulence-lab",
    spacecraft=craft,
    file_prefix="ts",
    pi="D. Miles",
    pi_affiliation="University of Iowa",
    example_time="2025-12-22 20:12:00",
    no_data_hint=("Choose another pass or day. What Exists on the Load Data page lists the passes of a day and the instruments "
                 "with data on it; an instrument can still be off during a single pass."),
    start=MISSION_START,
    servers=("the TRACERS portal of the University of Iowa", "the SPDF archive", "CDAWeb"),
    colors=CRAFT_COLORS,

    instruments={
        'MAG': _sensor(noise=NOISE['MAG'], correlation=True,
                       spectrum_note=" MAG: a tone at the spin frequency, 0.17 Hz, remains in some intervals."),
        'MAGIC': _sensor(correlation=True),
        'MSC': _sensor(noise=NOISE['MSC'], waves=True, spectrum_note=(
            " MSC: divided by the response of the sensor in the L2 files. Between 3 and 7 Hz it gives 0.9 to 1.5 times the power "
            "of MAG in four passes; below 3 Hz the sensor is too insensitive and the data are filtered out.")),
        'EFI': _sensor(noise=NOISE['EFI'], waves=True, spectrum_note=(
            " EFI: divided by the response of the sensor in the L2 files, filtered below 8 Hz. The axes turn with "
            "the spacecraft, so the sum of both components is the better choice.")),
        **{inst.short: _sensor() for key, inst in INSTRUMENTS.items() if key not in ('mag', 'magic', 'msc', 'efi')},
    },
    requests=TracersRequests(),
    describe=_describe,
    is_position=lambda df: df.attrs.get('inst') == 'orbit',
    notice=show_notice,
    place=known_place,
    main_field=model_field,

    marks=gyro_marks,
    marks_note=marks_note,
    marks_name="Ion Gyrofrequencies",
    marks_help="Gyrofrequencies of O⁺, He⁺ and H⁺, the quiet level of the instrument and, for MAG, 1/2πτ_c with the "
               "correlation time τ_c",
    noise_name="Quiet level",
    noise_source=". For MSC and EFI it also ends at the minimum below a separate emission, such as hiss. The noise is the quiet "
                 "level measured for this app in the public data of TRACERS 2, not a value of the instrument teams",
    spectrum_note=f"The spacecraft moves at {SPACECRAFT_KMS} km/s, faster than most of the plasma drifts here. A structure at "
                  f"rest that it crosses appears at f = {SPACECRAFT_KMS} km/s / λ: 1 Hz means {SPACECRAFT_KMS} km. Waves do not "
                  "follow this rule, and a spectrum alone does not tell the two apart. The ranges are only numbered: naming them "
                  "needs the plasma density and temperature, which TRACERS does not publish yet.",
    wavelet_samples=1 << 20,
    wavelet_columns=4000,

    pages={
        "Interval": ['overview', 'ts', 'summary'],
        "Environment": ['context', 'plasma'],
        "Spectra": ['psd', 'wavelet'],
        "Intermittency": ['pdf', 'sf', 'pvi', 'phase'],
    },
    own_pages={'overview': render_overview, 'context': render_context_page, 'plasma': render_plasma_page},
    form=render_request_form,
    orbit_form=render_orbit_form,
    form_defaults=form_defaults,
    form_keys=('level',),
    form_prefixes=('product_', 'coord_'),
    about=view_mission_modal,
    about_help="About the TRACERS mission",
    lede="Turbulence diagnostics for data of NASA's TRACERS mission, two spacecraft that cross the polar cusps in low Earth orbit. "
         "Choose an instrument and a pass, then open any page in the sidebar.",
    thanks="""We thank the TRACERS mission team, led by the University of Iowa and supported by NASA's Heliophysics Explorers
            Program, for the data used here, which are obtained from CDAWeb, the SPDF archive and the TRACERS portal.
            <a href="https://doi.org/10.1007/s11214-025-01184-4" target="_blank">Miles et al. 2025, Space Sci. Rev.</a>""",
    also_cite="Please also cite [Miles et al. (2025)](https://doi.org/10.1007/s11214-025-01184-4) for the mission, the "
              "papers of the instruments you use, listed under Mission Info, and follow the "
              "[rules of use](https://tracers.physics.uiowa.edu/rules-use) of the TRACERS team.",
)
use_mission(MISSION)
