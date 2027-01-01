"""
The orbit preview on the Load Data page.
"""

import streamlit as st

from errors import LOAD_ERRORS, explained
from session.positions import track
from session.request import TIME_FORMAT
from tracers_data import SPACECRAFT, craft
from ui.dial import CRAFT_COLORS, polar_dial
from ui.form_parts import step_heading, time_range_inputs
from ui.messages import show_problem
from ui.plot_state import show_figure

MAX_ORBIT_HOURS = 48


def render_orbit_form():
    """Orbits over both polar caps in magnetic coordinates."""
    from datetime import date, time as dtime
    step_heading(1, "Spacecraft")
    probes = st.multiselect("Spacecraft", list(SPACECRAFT), key="orb_probes", format_func=craft, label_visibility="collapsed")
    step_heading(2, "Time Range")
    for k, v in (("orb_start_date", date(2025, 12, 22)), ("orb_start_time", dtime(20, 0)),
                 ("orb_end_date", date(2025, 12, 22)), ("orb_end_time", dtime(21, 40))):
        st.session_state.setdefault(k, v)
    start, end = time_range_inputs("orb_")
    hours = (end - start).total_seconds() / 3600
    st.caption(f"One orbit takes about 97 minutes. Up to {MAX_ORBIT_HOURS} hours.")
    if hours <= 0:
        st.error("The end must be after the start. Change one of the two.")
    elif hours > MAX_ORBIT_HOURS:
        st.warning(f"The interval is {hours:.0f} hours long. Choose at most {MAX_ORBIT_HOURS} hours.")
    if not probes:
        st.caption("Pick at least one spacecraft")
    if st.button("Plot Orbits", type="primary", width="stretch", disabled=not (0 < hours <= MAX_ORBIT_HOURS) or not probes):
        st.session_state["orb_request"] = (tuple(p for p in SPACECRAFT if p in probes), start.strftime(TIME_FORMAT),
                                           end.strftime(TIME_FORMAT))
    req = st.session_state.get("orb_request")
    if not req:
        return
    chosen, t0, t1 = req
    tracks, errors = [], []
    with st.spinner("Loading orbits from SSCWeb"):
        for p in chosen:
            try:
                tracks.append((craft(p), CRAFT_COLORS[p], track(p, t0, t1), None))
            except LOAD_ERRORS as e:
                errors.append(explained(e, craft(p)))
    if errors:
        show_problem("Not every orbit was loaded", errors, st.warning)
    if not tracks:
        return
    for column, south in zip(st.columns(2), (True, False)):
        with column:
            name = "South" if south else "North"
            show_figure(polar_dial(tracks, south, f"{name}, {t0[:16]} – {t1[11:16]}", height=480), f"orbits_{name.lower()}",
                        scope=f"{t0}/{t1}")
    st.caption("Orbits from SSCWeb, one position a minute, in magnetic latitude and local time. Noon is at the top and dawn on "
               "the right in both views. Dots mark the end of each track.")
