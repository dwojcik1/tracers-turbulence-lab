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


@st.cache_data(show_spinner=False, ttl=6 * 3600, max_entries=4)
def regions_of_interest(probe: str):
    from tracers_data import roi_list
    return roi_list(probe)


@st.cache_data(show_spinner=False, ttl=6 * 3600, max_entries=64)
def passes_of_day(probe: str, day: str):
    """Regions of interest that start on a UTC day, with the magnetic place of the spacecraft in the middle."""
    import numpy as np
    import pandas as pd
    from errors import LOAD_ERRORS
    from tracers_data import magnetic_place, orbit
    roi = regions_of_interest(probe)
    d0 = pd.Timestamp(day)
    roi = roi[(roi['start'] >= d0) & (roi['start'] < d0 + pd.Timedelta(days=1))].reset_index(drop=True)
    roi['mlat'] = roi['mlt'] = np.nan
    if len(roi):
        try:
            place = magnetic_place(orbit(probe, roi['start'].iloc[0], roi['end'].iloc[-1]))
            middle = place.reindex(roi['start'] + (roi['end'] - roi['start']) / 2, method='nearest')
            roi['mlat'], roi['mlt'] = middle['mlat'].to_numpy(), middle['mlt'].to_numpy()
        except LOAD_ERRORS:          # the list is useful without the place
            pass
    return roi


def pass_of(probe: str, trange):
    """(list, row) of the region of interest that an interval covers best, or None."""
    import numpy as np
    import pandas as pd
    roi = regions_of_interest(probe)
    a, b = (pd.Timestamp(t) for t in trange)
    overlap = (np.minimum(roi['end'], b) - np.maximum(roi['start'], a)).dt.total_seconds().to_numpy()
    if not len(roi) or overlap.max() <= 0:
        return None
    return roi, int(np.argmax(overlap))
