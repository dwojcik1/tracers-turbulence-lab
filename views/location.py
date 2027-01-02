"""
Location and Solar Wind: where the spacecraft were in magnetic coordinates, the conditions upstream, and the measured field
against a model.
"""

import numpy as np
import streamlit as st

from sunearthlab.errors import LOAD_ERRORS, explained
from sunearthlab.ui.messages import show_problem

from session.field import model_field
from session.products import load_product
from session.positions import OMNI_PAD_H, clock_angle, cone_angle, middle_mlt, separation, solar_wind, track, upstream
from session.request import interval_text
from tracers_data import SPACECRAFT, craft
from ui.controls import control_row, page_head, server_only
from ui.dial import CRAFT_COLORS, polar_dial
from ui.plot_pages import PAGE_TITLES, beside_figure
from ui.plot_state import show_figure, show_notes, widget_key

_VIEWS = ["Location", "Upstream Solar Wind", "Model Magnetic Field"]
_ORBIT_PAD_MIN = 48            # minutes of orbit drawn either side of the interval: one orbit in all


def render_context_page(datasets: dict, info: dict, subsample_pts: int):
    page_head(PAGE_TITLES['render_context_page'])
    if server_only(info):
        return
    spans = list(dict.fromkeys(tuple(t) for _, t in info['contexts']))
    bar = control_row()
    view = bar.segmented_control("View", _VIEWS, default=_VIEWS[0], key=widget_key("ctx_view"), required=True,
                                 label_visibility="collapsed")
    trange = spans[0]
    if len(spans) > 1:
        if st.session_state.get(widget_key("ctx_span")) not in spans:
            st.session_state.pop(widget_key("ctx_span"), None)
        trange = bar.selectbox("Interval", spans, key=widget_key("ctx_span"), format_func=interval_text, width=330,
                               label_visibility="collapsed")
    if view == "Location":
        _render_location(trange)
    elif view == "Upstream Solar Wind":
        _render_solar_wind(trange)
    else:
        _render_model_field(trange)


def _num(v, f: str) -> str:
    return format(v, f).replace('-', '−') if np.isfinite(v) else "–"


def _place_table(places: dict, trange: tuple) -> str:
    """One column per spacecraft."""
    from sunearthlab.physics import gyrofrequencies
    columns = {}
    for p, place in places.items():
        b = model_field(p, trange)
        f = gyrofrequencies(b)
        a, c = place['mlat'].iloc[0], place['mlat'].iloc[-1]
        columns[p] = [f"{_num(a, '.1f')} to {_num(c, '.1f')}", _num(middle_mlt(place), '.1f'), _num(float(place['alt'].median()), '.0f'),
                      _num(b, ',.0f'), _num(f['O+'], '.1f'), _num(f['He+'], '.0f'), _num(f['H+'], '.0f')]
    rows = ["Magnetic latitude <small>°</small>", "Magnetic local time <small>h</small>", "Altitude <small>km</small>",
            "|B|, IGRF-14 <small>nT</small>", "f<sub>cO⁺</sub> <small>Hz</small>", "f<sub>cHe⁺</sub> <small>Hz</small>",
            "f<sub>cH⁺</sub> <small>Hz</small>"]
    head = "".join(f"<th>{craft(p)}</th>" for p in columns)
    body = "".join(f"<tr><td>{name}</td>" + "".join(f"<td>{c[i]}</td>" for c in columns.values()) + "</tr>"
                   for i, name in enumerate(rows))
    return f"<table class='lab-place'><tr><th></th>{head}</tr>{body}</table>"


def _render_location(trange: tuple):
    """Both spacecraft over the polar cap they cross, whichever is loaded."""
    import pandas as pd
    a, b = pd.Timestamp(trange[0]), pd.Timestamp(trange[1])
    pad = pd.Timedelta(minutes=_ORBIT_PAD_MIN)
    tracks, places, errors = [], {}, []
    with st.spinner("Loading orbits"):
        for p in SPACECRAFT:
            try:
                places[p] = track(p, *trange)
                tracks.append((craft(p), CRAFT_COLORS[p], track(p, str(a - pad), str(b + pad)), places[p]))
            except LOAD_ERRORS as e:
                errors.append(explained(e, craft(p)))
    if errors:
        show_problem("The location is not complete", errors, st.warning)
    if not places:
        return
    first = next(iter(places.values()))
    south = bool(first['mlat'].iloc[len(first) // 2] < 0)
    if b - a > pd.Timedelta(minutes=60):       # the interval crosses both caps
        south = st.segmented_control("Hemisphere", ["South", "North"], default="South", key=widget_key("ctx_cap"), required=True,
                                     label_visibility="collapsed") == "South"
    left, right = beside_figure(600, "location")
    with left:
        show_figure(polar_dial(tracks, south, f"{'South' if south else 'North'}, {interval_text(trange)}", height=580), "orbit",
                    scope=f"{trange[0]}/{south}")
    with right:
        st.markdown(_place_table(places, trange), unsafe_allow_html=True)
        st.caption("First and last magnetic latitude; the other rows are for the middle of the interval or its median.")
        if len(places) == 2 and (gap := separation(trange)):
            lead, lag, distance = gap
            st.caption(f"{craft(lead)} leads. {craft('1' if lead == '2' else '2')} passes the same place {lag:.0f} s later, "
                       f"{distance:.0f} km behind.")
    show_notes("Positions from SSCWeb, or from the MSC files when it does not answer, one a minute, in solar magnetic coordinates: the latitude and local time are those of a "
               "centered dipole, which can differ by a few degrees from corrected geomagnetic coordinates. Noon is at the top and "
               "dawn on the right. The thick part of an orbit is the loaded interval, with a dot at its end. SSCWeb positions "
               "differ from those in the MAG files by about 7 km, or 1 s along the orbit, which is also the accuracy of the "
               "separation. The IGRF field matches the measured one to about 1 %.")


def _wind_rows(med) -> list:
    """Medians of the upstream solar wind: [(name, value, unit)]."""
    f = lambda key, fmt: _num(med.get(key, np.nan), fmt)
    return [("Field |B|", f('B', '.1f'), "nT"), ("B<sub>y</sub> GSM", f('By_GSM', '.1f'), "nT"),
            ("B<sub>z</sub> GSM", f('Bz_GSM', '.1f'), "nT"), ("Clock angle", _num(clock_angle(med), '.0f'), "°"),
            ("Cone angle", _num(cone_angle(med), '.0f'), "°"), ("Speed", f('V', '.0f'), "km/s"),
            ("Density", f('n', '.1f'), "cm⁻³"), ("Dynamic pressure", f('Pdyn', '.2f'), "nPa"),
            ("Alfvén Mach number", f('M_A', '.1f'), ""), ("SYM-H", f('SYM_H', '.0f'), "nT"), ("AE", f('AE', '.0f'), "nT")]


def _render_solar_wind(trange: tuple):
    """The solar wind around the interval, with its medians beside it."""
    import pandas as pd
    from sunearthlab.plots import plot_stack
    try:
        with st.spinner("Loading OMNI solar wind"):
            o = solar_wind(trange)
    except LOAD_ERRORS as e:
        show_problem("The solar wind is not available", explained(e), st.warning)
        return
    if o.empty or o[['B', 'V']].isna().all().all():
        st.warning("OMNI has no solar wind data for this interval. It is published one to two months behind, and it has gaps.")
        return
    t0, t1 = pd.Timestamp(trange[0]), pd.Timestamp(trange[1])
    panels = [("B [nT]", [('B', '|B|', 'black'), ('By_GSM', 'B<sub>y</sub> GSM', '#2ca02c'),
                          ('Bz_GSM', 'B<sub>z</sub> GSM', '#d62728')]),
              ("V [km/s]", [('V', 'V', 'black')]), ("n [cm⁻³]", [('n', 'n', 'black')]),
              ("P<sub>dyn</sub> [nPa]", [('Pdyn', 'P<sub>dyn</sub>', 'black')]),
              ("[nT]", [('SYM_H', 'SYM-H', 'black'), ('AE', 'AE', '#1f77b4')])]
    fig = plot_stack([dict(kind='lines', ytitle=ytitle, traces=[(name, o.index, o[col].to_numpy(), color)
                                                                for col, name, color in series if col in o])
                      for ytitle, series in panels], title=f"Upstream solar wind, {t0.day} {t0:%B %Y}", panel_height=105)
    for i in range(len(panels)):
        fig.add_vrect(x0=t0, x1=t1, fillcolor='#3566d6', opacity=0.18, line_width=0, row=i + 1, col=1)
        fig.update_yaxes(nticks=4, row=i + 1, col=1)
    left, right = st.columns([5, 2], gap="large")
    with left:
        show_figure(fig, "solar_wind_omni", scope=trange[0])
    with right:
        rows = "".join(f"<tr><td>{a}</td><td>{b} <span>{u}</span></td></tr>" for a, b, u in _wind_rows(upstream(o, trange)))
        st.markdown(f"<table class='lab-stats lab-units'><tr class='grp'><td colspan='2'>Medians over the interval</td></tr>"
                    f"{rows}</table>", unsafe_allow_html=True)
    show_notes(f"1-min OMNI data, time-shifted to the bow shock nose (King and Papitashvili 2005), {OMNI_PAD_H} h either side of the "
               "interval, which is shaded. The effect reaches the cusp later: the solar wind still has to cross the magnetosheath, and "
               "the ions have to travel down the field line, together some 5 to 20 minutes. The clock angle is the direction of "
               "the interplanetary field in the GSM Y–Z plane: 0° is north, ±180° south, where reconnection at the dayside "
               "magnetopause is favored. The cone angle is between the field and the Sun-Earth line.")


_MODEL_STEP = '10s'          # the model changes slowly along the orbit


@st.cache_data(show_spinner=False, ttl=6 * 3600, max_entries=8)
def _model_field(probe: str, trange: tuple):
    """(times, |B| of IGRF, external field of T96 in SM or None without solar wind data, drivers)."""
    import pandas as pd
    from sunearthlab.physics import igrf_nec, t96_external
    from tracers_data import position_at
    times = pd.date_range(trange[0], trange[1], freq=_MODEL_STEP).as_unit('ns')
    times = times[::int(np.ceil(len(times) / 400))]
    geo = position_at(probe, times.values.astype(np.int64))
    o = solar_wind(trange)[['Pdyn', 'SYM_H', 'By_GSM', 'Bz_GSM']]
    drivers = o.interpolate(method='time', limit=10, limit_area='inside')
    drivers = drivers.reindex(drivers.index.union(times)).interpolate(method='time', limit_area='inside').reindex(times)
    external = None if drivers.isna().any(axis=1).all() else t96_external(times.values, geo, *drivers.to_numpy().T)
    return times, np.linalg.norm(igrf_nec(times.values, geo), axis=1), external, drivers.median()


def _render_model_field(trange: tuple):
    """|B| against IGRF, and the perturbation against the field of the magnetospheric currents in T96."""
    from sunearthlab.physics import T96_VALID
    from sunearthlab.plots import plot_stack
    try:
        with st.spinner("Computing the model field"):
            times, igrf, external, drivers = _model_field('2', trange)
    except LOAD_ERRORS as e:
        show_problem("The model field is not available", explained(e), st.warning)
        return
    try:
        with st.spinner("Loading MAG"):
            full, delta = (load_product('mag', product, '2', trange, coord)['MAG'] for product, coord in (('b', 'geo'), ('db', 'sm')))
    except LOAD_ERRORS as e:
        show_problem("There is no measured field to compare with", explained(e), st.warning)
        full = delta = None
    if external is None:
        st.warning("OMNI has no solar wind data for this interval, so only the internal field (IGRF) is shown.")
    red, step = '#d62728', max(1, len(full) // 4000) if full is not None else 1
    panels = [{'kind': 'lines', 'ytitle': '|B|<br>[nT]', 'traces':
               ([('MAG', full.index[::step], full['Bt'].to_numpy()[::step], 'black')] if full is not None else []) + [('IGRF', times, igrf, red)]}]
    for i, c in enumerate('xyz'):
        traces = [('MAG − IGRF', delta.index[::step], delta[f'B{c}'].to_numpy()[::step], 'black')] if delta is not None else []
        traces += [('T96', times, external[:, i], red)] if external is not None else []
        if traces:
            panels.append({'kind': 'lines', 'ytitle': f'δB<sub>{c}</sub> SM<br>[nT]', 'traces': traces})
    left, right = st.columns([5, 2], gap="large")
    with left:
        show_figure(plot_stack(panels, title=f"TRACERS 2, {interval_text(trange)}", panel_height=130), "model_field", scope=trange[0])
    with right:
        rows = []
        if full is not None:
            rows.append(("|B| − IGRF", _num(float(np.nanmedian(full['Bt'] - np.interp(full.index.values.astype(np.int64), times.values.astype(np.int64), igrf))), '.1f'), "nT"))
            rows += [(f"δB<sub>{c}</sub> SM, MAG", _num(float(delta[f'B{c}'].median()), '.1f'), "nT") for c in 'xyz']
        if external is not None:
            rows += [(f"δB<sub>{c}</sub> SM, T96", _num(float(np.nanmedian(external[:, i])), '.1f'), "nT") for i, c in enumerate('xyz')]
        st.markdown("<table class='lab-stats lab-units'><tr class='grp'><td colspan='2'>Medians over the interval</td></tr>"
                    + "".join(f"<tr><td>{a}</td><td>{v} <span>{u}</span></td></tr>" for a, v, u in rows) + "</table>", unsafe_allow_html=True)
        names = {'Pdyn': 'P_dyn', 'SYM_H': 'SYM-H', 'By_GSM': 'B_y', 'Bz_GSM': 'B_z'}
        outside = [f"{names[k]} {drivers[k]:.3g} (fitted {lo:g} to {hi:g})" for k, (lo, hi) in T96_VALID.items()
                   if np.isfinite(drivers[k]) and not lo <= drivers[k] <= hi]
        if outside:
            st.caption(":material/warning: Solar wind outside the range T96 was fitted to: " + "; ".join(outside) + ".")
    show_notes("IGRF-14 is the field of the Earth itself. T96 (Tsyganenko 1995; Tsyganenko and Stern 1996) adds the smooth field of the "
               "currents in the magnetosphere for the dynamic pressure, B_y, B_z and SYM-H of OMNI. What MAG shows beyond both is mostly "
               "the field of local field-aligned currents and waves, which no model of this kind contains. The MAG team also "
               "removes a slow part of the perturbation along each orbit, so a constant difference to T96 means little. Solar magnetic "
               "coordinates: z along the dipole, x toward the Sun. TRACERS 1 has no public magnetometer data.")
