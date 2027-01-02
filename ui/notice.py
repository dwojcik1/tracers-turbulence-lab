"""
What to know about an instrument before using its data.
"""

import streamlit as st

from tracers_data import INSTRUMENTS


def show_notice(*frames):
    """One line for each instrument with what to know before using its data."""
    lines = {}
    for df in frames:
        if (inst := INSTRUMENTS.get(df.attrs.get('inst'))) and inst.notice:
            n = df.attrs.get('clipped', 0)
            lines[f"{inst.short}{' level 3' if inst.level == 'L3' else ''}: {inst.notice}."
                  + (f" Peaks are cut off at the limit of the sensor in {n} packet{'s' if n != 1 else ''} of 0.5 s." if n else "")] = None
    for line in lines:
        st.caption(f":material/warning: {line}")
