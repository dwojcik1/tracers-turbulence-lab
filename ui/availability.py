"""
What exists on a day: the instruments with data and the passes through the region of interest.
"""

import streamlit as st

from errors import LOAD_ERRORS, explained
from session.products import inventory_of_day, passes_of_day
from tracers_data import INSTRUMENTS, SPACECRAFT, craft
from ui.messages import show_problem
from ui.text import duration_text


def _pick_pass(table_key: str, rows_key: str):
    """Table row picked: put that pass into the time range."""
    selected = st.session_state.get(table_key)
    rows = selected.selection.rows if selected else []
    spans = st.session_state.get(rows_key)
    if not rows or not spans or rows[0] >= len(spans):
        return
    start, end = spans[rows[0]]
    S = st.session_state
    S["start_date"], S["start_time"], S["end_date"], S["end_time"] = start.date(), start.time(), end.date(), end.time()


def _instruments_table(found: dict) -> str:
    head = "".join(f"<th>{name}</th>" for name in SPACECRAFT.values())
    word = lambda k, p: "data" if found.get((k, p)) else "no data" if p in INSTRUMENTS[k].craft else "not public"
    body = "".join(f"<tr><td>{inst.short}</td>" + "".join(f"<td class='word'>{word(k, p)}</td>" for p in SPACECRAFT) + "</tr>"
                   for k, inst in INSTRUMENTS.items() if inst.dataset)
    return f"<table class='lab-place'><tr><th></th>{head}</tr>{body}</table>"


def render_availability(start, probes: list):
    """The passes of the start date, one click from the time range, beside the instruments with data on that day."""
    from functools import partial
    import pandas as pd
    day = start.strftime("%Y-%m-%d")
    with st.expander(f"What Exists on {day}", expanded=True, key="what_exists"):
        probe = probes[0]
        if len(probes) > 1:
            probe = st.segmented_control("Passes of", probes, default=probes[0], format_func=craft,
                                         key="avail_probe_" + "".join(probes)) or probes[0]
        left, right = st.columns([5, 3], gap="large")
        with left:
            try:
                with st.spinner("Loading the passes of this day"):
                    passes = passes_of_day(probe, day)
            except LOAD_ERRORS as e:
                show_problem("The passes of this day are not known", explained(e), st.warning)
                passes = None
            if passes is not None and not len(passes):
                st.caption(f"No region of interest was planned for {craft(probe)} on this day. Choose another day, or "
                           "type the times to load back-orbit data.")
            elif passes is not None:
                spans = [(a.to_pydatetime(), b.to_pydatetime()) for a, b in zip(passes['start'], passes['end'])]
                rows_key, table_key = f"_passes_{probe}_{day}", f"passes_{probe}_{day}"
                st.session_state[rows_key] = spans
                number = lambda v, f: format(v, f).replace('-', '−') if pd.notna(v) else "–"
                table = pd.DataFrame({
                    'Start': [f"{a:%H:%M:%S}" for a, _ in spans], 'End': [f"{b:%H:%M:%S}" for _, b in spans],
                    'Length': [duration_text(a, b) for a, b in spans],
                    'MLAT [°]': [number(v, '.0f') for v in passes['mlat']], 'MLT [h]': [number(v, '.1f') for v in passes['mlt']]})
                st.dataframe(table, hide_index=True, width="stretch", key=table_key, selection_mode="single-row",
                             on_select=partial(_pick_pass, table_key, rows_key), height=min(35 * (len(table) + 1) + 3, 390))
                st.caption(f"Regions of interest (ROI) of {craft(probe)}: the passes with high data rates, most of them "
                           "through the southern cusp. Pick a row to fill in its times. MLAT and MLT are the magnetic "
                           "latitude and local time in the middle of the pass.")
        with right:
            try:
                with st.spinner("Asking CDAWeb which instruments have data"):
                    st.markdown(_instruments_table(inventory_of_day(day)), unsafe_allow_html=True)
                st.caption("At CDAWeb on this day. An instrument can still be off during a single pass, which is common "
                           "on TRACERS 1: without a working battery it runs in sunlight only.")
            except LOAD_ERRORS as e:
                show_problem("The instruments with data are not known", explained(e), st.warning)
