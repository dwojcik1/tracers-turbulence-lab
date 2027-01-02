"""
The form that loads TRACERS data.
"""

import streamlit as st

from sunearthlab.ui.form_parts import duration_problem, example_events, step_heading, time_range_inputs, time_text
from sunearthlab.ui.load_list import load_list
from sunearthlab.ui.text import duration_text

from session.request import request_item
from tracers_data import COORDS, INSTRUMENTS, LEVELS, SPACECRAFT, coordinates, craft, on_disk, product_label
from ui.availability import render_availability

INSTRUMENT_DESC = {
    'mag': "DC magnetic field, 16 samples/s along the whole orbit. TRACERS 2 only.",
    'msc': "Magnetic field of waves, 2048 samples/s, without gaps inside a region of interest (ROI). Corrected here for the "
           "response of the sensor.",
    'efi': "Electric field of waves in the spin plane, 2048 samples/s, without gaps inside a region of interest (ROI). "
           "Corrected here for the response of the sensor. The DC electric field is not public yet.",
    'ace': "Electrons from 20 eV to 13.5 keV, a spectrum every 50 ms in a region of interest (ROI) and every 6.4 s outside.",
    'aci': "Ions from 8 eV to 20 keV, a spectrum every 0.3 s in a region of interest (ROI) and about every 40 s outside.",
    'magic': "Second magnetometer, a technology test, 16 samples/s. TRACERS 2 only. Use it where MAG has no data.",
    'orbit': "Position of the spacecraft, one a minute, in Earth radii.",
    'pad': "Electrons sorted by their angle to the magnetic field, from ACE and MAG. Near 0° they move along the field: down in "
           "the northern cusp, up in the southern one. Near 180° it is the other way round.",
    'wna': "Spectra, polarization, wave normal angle and Poynting flux in bands of 20 Hz up to 1 kHz, computed by the team with PRASSADCO from "
           "MSC and EFI. TRACERS 2 only, and only at SPDF.",
}
COORD_HELP = ("FAC: z along the IGRF model field, y along z × R, x completes the set, so x and y are perpendicular to the field. "
              "SM: z along the dipole. GEO turns with the Earth, GEI does not. NEC: north, east, down. TSCS turns with "
              "the spacecraft every 6 s.")

# Starting points where MAG, MSC, EFI, ACE and ACI of TRACERS 2 all have data (checked)
EXAMPLE_EVENTS = [
    ("Active cusp pass with strong ion precipitation, 22 December 2025", '2', "2025-12-22 20:09:28", "2025-12-22 20:16:08"),
    ("Quiet pass of the same day, for comparison", '2', "2025-12-22 00:48:41", "2025-12-22 00:55:41"),
]


def form_defaults() -> dict:
    """What the form starts with."""
    from datetime import date, time as dtime
    day = date(2025, 12, 22)
    return {"probes": ['2'], "level": 'L2', "inst_key": 'mag', "start_date": day, "end_date": day,
            "start_time": dtime(20, 9, 28), "end_time": dtime(20, 16, 8), "orb_probes": list(SPACECRAFT)}


def _downloads_text(items: list) -> str:
    missing = sum(not on_disk(it) for it in items)
    return f"{missing} download{'s' if missing != 1 else ''}, about 5 to 30 s for a pass" if missing else "Already on this server"


def _select(column, label: str, options: list, key: str, **kwargs):
    """A select box that starts with its first option when the state holds another instrument's choice."""
    if st.session_state.get(key) not in options:
        st.session_state[key] = options[0]
    return column.selectbox(label, options, key=key, **kwargs)


def render_request_form():
    """Steps for one choice of data. Choices go into the load list, each with its own spacecraft, product, coordinates
    and time range."""
    step_heading(1, "Instrument and Spacecraft")
    level = st.segmented_control("Data Level", list(LEVELS), key="level", format_func=LEVELS.get, required=True,
                                 help="Level 2: calibrated measurements of one instrument. Level 3: quantities the TRACERS team "
                                      "derived from several of them.")
    c_inst, c_probe = st.columns(2)
    inst_key = _select(c_inst, "Instrument", [k for k, i in INSTRUMENTS.items() if i.level == level], "inst_key",
                       format_func=lambda k: f"{INSTRUMENTS[k].name} ({INSTRUMENTS[k].short})")
    inst = INSTRUMENTS[inst_key]
    probes = c_probe.multiselect("Spacecraft", list(SPACECRAFT), key="probes", format_func=craft,
                                 placeholder="Choose one or both",
                                 help="The two follow each other on the same orbit, 10 to 120 s apart.")
    probes = [p for p in SPACECRAFT if p in probes]
    st.caption(INSTRUMENT_DESC[inst_key])
    if inst.notice:
        st.caption(f":material/warning: {inst.notice[0].upper()}{inst.notice[1:]}.")
    public = [p for p in probes if p in inst.craft]
    if len(public) < len(probes):
        st.warning(f"{craft('1')} has no public {inst.short} data. "
                   + ("Only TRACERS 2 is loaded." if public else "Choose TRACERS 2."))

    step_heading(2, "Data Product")
    cols = st.columns(2)
    product = _select(cols[0], "Product", list(inst.products), f"product_{inst_key}",
                      format_func=lambda r: product_label(inst_key, r))
    coords = list(coordinates(inst_key, product, public or list(inst.craft)))
    coord = coords[0]
    if coord:
        coord = _select(cols[1], "Coordinates", coords, f"coord_{inst_key}_{product}", format_func=COORDS.get, help=COORD_HELP)
    if inst_key == 'msc' and '1' in public:
        st.caption("TRACERS 1 has no MSC data in field-aligned coordinates, because its attitude is not public. The sum over the "
                   "components does not depend on the coordinates, so its spectra can still be compared.")
    st.caption(f"Only the chosen time range is downloaded, at most {inst.max_hours:g} h at once, from the first server that has "
               "it: the TRACERS portal in Iowa, the SPDF archive of NASA or CDAWeb.")

    step_heading(3, "Time Range")
    example_events(EXAMPLE_EVENTS, "Start from an example event (optional): fills in TRACERS 2 and the time range")
    start, end = time_range_inputs(step=1)
    trange = (time_text(start), time_text(end))
    current = [request_item(inst_key, product, p, coord, trange) for p in public] if end > start else []
    if not duration_problem(start, end):
        st.caption(f"Duration {duration_text(start, end)}")
    if not probes:
        st.warning("Choose at least one spacecraft")
    else:
        render_availability(start, probes)

    step_heading(4, "Load List")
    load_list(current, lambda it: INSTRUMENTS[it['inst']].short, _downloads_text, "1 to 3")
