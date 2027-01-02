"""
Place of a spacecraft in magnetic coordinates, and the solar wind upstream of the Earth.
"""

import numpy as np
import streamlit as st

from session.products import pass_of

OMNI_PAD_H = 2            # hours of solar wind shown either side of the interval


@st.cache_data(show_spinner=False, ttl=6 * 3600, max_entries=32)
def track(probe: str, start: str, end: str):
    """Magnetic latitude, local time and altitude along the orbit."""
    import pandas as pd
    from tracers_data import magnetic_place, orbit
    place = magnetic_place(orbit(probe, start, end))
    inside = place.loc[pd.Timestamp(start).floor('min'):pd.Timestamp(end).ceil('min')]
    return inside if len(inside) > 1 else place


@st.cache_data(show_spinner=False, ttl=3600, max_entries=8)
def solar_wind(trange: tuple):
    import pandas as pd
    from tracers_data import load_omni
    pad = pd.Timedelta(hours=OMNI_PAD_H)
    return load_omni(pd.Timestamp(trange[0]) - pad, pd.Timestamp(trange[1]) + pad)


def place_text(place) -> str:
    """'−65 to −80° MLAT, 10.1 h MLT' for a track()."""
    deg = lambda v: f"{v:.0f}".replace('-', '−')
    a, b = place['mlat'].iloc[0], place['mlat'].iloc[-1]
    lat = f"{deg(a)}°" if abs(a - b) < 1 else f"{deg(a)} to {deg(b)}°"
    return f"{lat} MLAT, {middle_mlt(place):.1f} h MLT"


def middle_mlt(place) -> float:
    """Magnetic local time in the middle of a track: a mean over midnight would be wrong."""
    return float(place['mlt'].iloc[len(place) // 2])


def known_place(info) -> str:
    """Place of a short interval for the sidebar, '' for long ones and when the orbit is not available."""
    import pandas as pd
    from sunearthlab.errors import LOAD_ERRORS
    probe, trange = info.get('probe'), info.get('trange')
    if not probe or not trange or (pd.Timestamp(trange[1]) - pd.Timestamp(trange[0])) > pd.Timedelta(minutes=30):
        return ''
    try:
        return place_text(track(probe, *trange))
    except LOAD_ERRORS:
        return ''


def neighbor_pass(probe: str, trange, direction: int):
    """The interval moved to the region of interest before (-1) or after (+1), or None outside of one."""
    import pandas as pd
    found = pass_of(probe, trange)
    if found is None:
        return None
    roi, i = found
    if not 0 <= i + direction < len(roi):
        return None
    a, b = (pd.Timestamp(t) for t in trange)
    here, there = roi.iloc[i], roi.iloc[i + direction]
    if (b - a) > 3 * (here['end'] - here['start']):
        return None                                   # several passes: move by the length of the interval
    start, end = there['start'] + (a - here['start']), there['end'] + (b - here['end'])
    return (start, end) if end > start else None


def upstream(omni, trange):
    """Medians of the solar wind in the interval, NaN where there is none."""
    import pandas as pd
    a, b = pd.Timestamp(trange[0]).floor('min'), pd.Timestamp(trange[1]).ceil('min')
    return omni.loc[a:b].median(numeric_only=True) if len(omni) else pd.Series(dtype=float)


def cone_angle(med) -> float:
    return float(np.degrees(np.arccos(np.clip(abs(med.get('Bx', np.nan)) / med.get('B', np.nan), 0, 1))))


def clock_angle(med) -> float:
    """Direction of the interplanetary field in the GSM Y–Z plane: 0° north, 180° south."""
    return float(np.degrees(np.arctan2(med.get('By_GSM', np.nan), med.get('Bz_GSM', np.nan))))


@st.cache_data(show_spinner=False, ttl=6 * 3600, max_entries=32)
def separation(trange: tuple):
    """(spacecraft in front, seconds the other passes later, km between them), or None when they are not in tandem."""
    import pandas as pd
    from session.field import SPACECRAFT_KMS
    from tracers_data import position_at
    a, b = (pd.Timestamp(t) for t in trange)
    middle = (a + (b - a) / 2).value
    lags = np.arange(-240.0, 240.5, 0.5)
    here = position_at('2', np.array([middle - 60_000_000_000, middle, middle + 60_000_000_000]))[1]
    there = position_at('1', middle + (lags * 1e9).astype(np.int64))
    distance = np.linalg.norm(there - here, axis=1)
    i = int(np.argmin(distance))
    if i in (0, len(lags) - 1):
        return None
    return ('2' if lags[i] > 0 else '1'), abs(float(lags[i])), abs(float(lags[i])) * SPACECRAFT_KMS
