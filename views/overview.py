"""
Event Overview: particles, field perturbation and waves of one pass.
"""

import numpy as np
import streamlit as st

from sunearthlab.errors import LOAD_ERRORS, DataError, combined, explained
from sunearthlab.mission import mission
from sunearthlab.sources import forget_failures
from sunearthlab.ui.controls import control_row, pick_context, server_only
from sunearthlab.ui.datasets import interval_title, title_span
from sunearthlab.ui.drawing import DRAWN_POINTS, spectrogram_panel, subsample
from sunearthlab.ui.messages import show_problem
from sunearthlab.ui.plot_state import details_area, plot_suffix, show_figure, show_notes, widget_key
from sunearthlab.ui.timing import timed

from session.field import gyro_marks, marks_note
from session.products import load_product
from session.request import request_item
from tracers_data import INSTRUMENTS, SPACECRAFT, WAVEFORM_HZ, craft, prefetch

# panel -> instrument, product, coordinates and, for level 3, the name of the dataset
_PANELS = {"Electrons": ('ace', 'flux', ''), "Pitch Angles": ('pad', 'angles', '', 'Pitch Angles 0.1–1 keV'), "Ions": ('aci', 'flux', ''),
           "Magnetic Perturbation": ('mag', 'db', 'fac'), "Magnetic Waves": ('msc', 'all', 'tscs'),
           "Electric Waves": ('efi', 'all', 'tscs'), "Wave Normal Angle": ('wna', 'polarization', '', 'Wave Normal Angle'),
           "Ellipticity": ('wna', 'polarization', '', 'Ellipticity')}
_DEFAULT = ["Electrons", "Ions", "Magnetic Perturbation", "Magnetic Waves", "Electric Waves"]


@st.cache_data(show_spinner=False, ttl=6 * 3600, max_entries=24)
def _wave_power(inst: str, product: str, coord: str, probe: str, trange: tuple):
    """(times, frequencies, PSD summed over the components, attrs) of a wave sensor."""
    import pandas as pd
    from wave_sensors import wave_spectrogram
    from sunearthlab.ui.datasets import vector_components
    df = next(iter(load_product(inst, product, probe, trange, coord).values()))
    t, f, p = wave_spectrogram(df[vector_components(df)].to_numpy(), df.index.values.astype('datetime64[ns]').astype(np.int64),
                               1 / WAVEFORM_HZ, df.attrs['lowest_hz'])
    return pd.DatetimeIndex(t.astype('datetime64[ns]')), f, p, dict(df.attrs)


def _panel_data(probe: str, trange: tuple, panels: list) -> tuple:
    """({panel: data}, errors) for the chosen panels."""
    items = {name: request_item(*_PANELS[name][:2], probe, _PANELS[name][2], trange) for name in panels}
    out, errors = {}, []
    wanted = {}
    for name, it in items.items():
        if problems := mission().requests.problems([it]):
            errors.append(combined(problems))
        elif probe in INSTRUMENTS[it['inst']].craft:
            wanted[name] = it
        else:
            errors.append(DataError(f"{name}: {craft(probe)} has no public {INSTRUMENTS[it['inst']].short} data", "Choose TRACERS 2."))
    prefetch(list(wanted.values()))
    for name, it in wanted.items():
        try:
            if it['inst'] in ('msc', 'efi'):
                out[name] = _wave_power(it['inst'], it['product'], it['coord'], probe, trange)
            else:
                loaded = load_product(it['inst'], it['product'], probe, trange, it['coord'])
                out[name] = loaded[_PANELS[name][3]] if len(_PANELS[name]) > 3 else next(iter(loaded.values()))
        except LOAD_ERRORS as e:
            errors.append(explained(e, name))
    return out, errors


_L3_NOTE = ("Level 3: the pitch angle is that between the electrons and the magnetic field. The wave normal angle is that between the "
            "direction of a wave and the field, and the ellipticity is −1 for left-handed, 0 for linear and +1 for right-handed "
            "polarization; both are drawn only where the magnetic power is above the quiet level of MSC.")


def render_overview(datasets: dict, info: dict):
    import pandas as pd
    from sunearthlab.plots import plot_stack, with_gaps, COMPONENT_COLORS
    if server_only(info):
        return
    bar = control_row()
    info = pick_context(bar, info, "ov_context")
    trange = tuple(info['trange'])
    probes = list(SPACECRAFT)
    probe = bar.segmented_control("Spacecraft", probes, default=info['probe'], key=widget_key(f"ov_probe_{info['probe']}_{trange[0]}"),
                                  format_func=craft, required=True, help="Either one, also if it is not loaded")
    panels = bar.pills("Panels", list(_PANELS), selection_mode="multi", default=_DEFAULT, key=widget_key("ov_panels"),
                       help="Pitch angles, wave normal angle and ellipticity are level 3 data")
    if not panels:
        st.caption("Pick at least one panel")
        return
    panels = [p for p in _PANELS if p in panels]
    with st.spinner("Loading the overview panels"), timed("Overview"):
        data, errors = _panel_data(probe, trange, panels)
        marks = gyro_marks({'probe': probe, 'trange': trange})
    out, first_index = [], None
    for name in [p for p in panels if p in data]:
        d = data[name]
        if name in ("Magnetic Waves", "Electric Waves"):
            times, freqs, power, about = d
            unit = about['unit']
            times, freqs, z = with_gaps(times, power.T, freqs)
            symbol = 'δB' if unit == 'nT' else 'δE'
            out.append({'kind': 'wavelet', 'times': times, 'freqs': freqs, 'power': z, 'coi': np.zeros(len(times)), 'marks': marks,
                        'unit': f"{unit}²/Hz" if unit == 'nT' else f"({unit})²/Hz", 'ytitle': f"{symbol} waves<br>f [Hz]"})
        elif d.attrs['kind'] == 'spectrogram':
            out.append(spectrogram_panel(name, d))
            times = d.index
        else:
            sub = subsample(d[['Bx', 'By', 'Bz']], max(3000, DRAWN_POINTS // 4))
            out.append({'kind': 'lines', 'ytitle': "δB FAC<br>[nT]", 'traces': [
                (f"δB<sub>{s}</sub>", sub.index, sub[c].to_numpy(), color)
                for c, s, color in zip(sub, ('⊥1', '⊥2', '∥'), COMPONENT_COLORS)]})
            times = d.index
        if first_index is None or len(times) and times[-1] - times[0] > first_index[-1] - first_index[0]:
            first_index = times
    if errors:
        show_problem("Some panels are missing", errors, st.warning)
        if st.button("Try Again", key="ov_again" + plot_suffix()):
            forget_failures()
            st.rerun()
    if not out:
        return
    axis = pd.DataFrame(index=first_index[:0])
    axis.attrs.update(probe=probe, trange=trange)
    title = interval_title(probe, "Overview", '', title_span(pd.DataFrame(index=first_index), trange))
    show_figure(plot_stack(out, title=title), "event_overview", scope="/".join([probe, trange[0]] + [n for n in panels if n in data]),
                frame=axis, label=craft(probe))
    with details_area():
        if marks and any(n.endswith("Waves") for n in data):
            st.caption(marks_note({'probe': probe, 'trange': trange}, marks))
        show_notes("Electrons (ACE) and ions (ACI): differential energy flux, mean over the look directions. Magnetic Perturbation: "
                   "MAG minus the IGRF model field in field-aligned coordinates. ∥ is along the model field, ⊥2 along z × R with R "
                   "from the Earth to the spacecraft, which is mostly east or west, and ⊥1 completes the set. Waves: power of MSC "
                   "and EFI summed over their components, from windows of 0.5 s, divided by the response of the sensors. Outside "
                   "the regions of interest the wave sensors record 0.5 s about once a minute, drawn as thin lines from 12 Hz up. "
                   "Snapshots that MSC flags as clipped at its limit are left out. " + _L3_NOTE)
