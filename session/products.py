"""
Products of one spacecraft, cached for every user of this server.
"""

import streamlit as st


# Few entries: a pass of search-coil data takes 20 MB in memory. The files stay on disk, so reading one again is quick.
@st.cache_data(show_spinner=False, ttl=6 * 3600, max_entries=16)
def load_product(inst: str, product: str, probe: str, trange: tuple, coord: str) -> dict:
    from tracers_data import load
    return load(inst, product, probe, trange, coord)


@st.cache_data(show_spinner=False, ttl=6 * 3600, max_entries=64)
def inventory_of_day(day: str) -> dict:
    from tracers_data import day_inventory
    return day_inventory(day)


@st.cache_data(show_spinner=False, ttl=6 * 3600, max_entries=64)
def waveforms_of_day(probe: str, day: str) -> list:
    from tracers_data import wave_stretches
    return wave_stretches(probe, day)


@st.cache_data(show_spinner=False, ttl=6 * 3600, max_entries=4)
def regions_of_interest(probe: str):
    from tracers_data import roi_list
    return roi_list(probe)


@st.cache_data(show_spinner=False, ttl=6 * 3600, max_entries=64)
def passes_of_day(probe: str, day: str):
    """Passes that start on a UTC day, planned or with waveforms: start, end and the magnetic place in the middle."""
    import numpy as np
    import pandas as pd
    from sunearthlab.errors import LOAD_ERRORS
    from tracers_data import magnetic_place, orbit
    roi, d0 = regions_of_interest(probe), pd.Timestamp(day)
    roi = roi[(roi['start'] >= d0) & (roi['start'] < d0 + pd.Timedelta(days=1))][['start', 'end']]
    try:
        more = [(a.floor('s'), b.ceil('s')) for a, b in waveforms_of_day(probe, day)
                if not ((roi['start'] < b) & (roi['end'] > a)).any()]
        roi = pd.concat([roi, pd.DataFrame(more, columns=['start', 'end'])]) if more else roi
    except LOAD_ERRORS:              # the plan is useful without it
        pass
    roi = roi.sort_values('start').reset_index(drop=True)
    roi['mlat'] = roi['mlt'] = np.nan
    if len(roi):
        try:
            place = magnetic_place(orbit(probe, roi['start'].iloc[0], roi['end'].iloc[-1]))
            middle = place.reindex(roi['start'] + (roi['end'] - roi['start']) / 2, method='nearest', tolerance=pd.Timedelta(minutes=2))
            roi['mlat'], roi['mlt'] = middle['mlat'].to_numpy(), middle['mlt'].to_numpy()
        except LOAD_ERRORS:          # so is the list without the place
            pass
    return roi


def pass_of(probe: str, trange):
    """(list, row) of the region of interest that an interval covers best, or None."""
    import numpy as np
    import pandas as pd
    roi = regions_of_interest(probe)
    a, b = (pd.Timestamp(t) for t in trange)
    overlap = (roi['end'].clip(upper=b) - roi['start'].clip(lower=a)).dt.total_seconds().to_numpy()
    if not len(roi) or overlap.max() <= 0:
        return None
    return roi, int(np.argmax(overlap))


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
