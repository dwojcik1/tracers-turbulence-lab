"""
Plasma Parameters: what the particle instruments and the magnetic field give, without the cold background plasma.
"""

import numpy as np
import streamlit as st

from sunearthlab.errors import LOAD_ERRORS, explained
from sunearthlab.mission import mission
from sunearthlab.ui.controls import control_row, pick_context, server_only
from sunearthlab.ui.datasets import interval_title
from sunearthlab.ui.messages import show_problem
from sunearthlab.ui.plot_state import details_area, show_figure, show_notes, widget_key
from sunearthlab.ui.text import table_html

from session.field import ION_LABELS, model_field
from session.products import load_product
from session.request import request_item
from tracers_data import craft, prefetch
from ui.notice import show_notice

_SPECIES = {'e': ('ace', 'Electrons', '#1f77b4'), 'i': ('aci', 'Ions', '#d62728')}
_PANELS = [('density', 'n<br>[cm⁻³]', 'n'), ('temperature', 'T<br>[eV]', 'T'), ('energy_flux', 'Energy flux<br>[mW/m²]', 'Q'),
           ('mean_energy', 'Mean energy<br>[eV]', '⟨E⟩')]
_LOWEST_EV = {'e': 0.0, 'i': 50.0}          # below it ACI sees the cold ions the spacecraft runs into, once a spin
_FLOOR = 3.0          # a moment counts where the energy flux is this many times its median scatter


@st.cache_data(show_spinner=False, ttl=6 * 3600, max_entries=32)
def _moments(species: str, probe: str, trange: tuple):
    """Moments of ACE or ACI as a DataFrame, in means over a second when the spectra come faster than that."""
    import pandas as pd
    from sunearthlab.physics import particle_moments
    inst, name, _ = _SPECIES[species]
    df = load_product(inst, 'flux', probe, trange, '')[name]
    about, channels = dict(df.attrs), np.asarray(df.attrs['channels'])
    df, channels = df.loc[:, channels >= _LOWEST_EV[species]], channels[channels >= _LOWEST_EV[species]]
    df = df.resample('1s').mean().dropna(how='all')
    m = pd.DataFrame(particle_moments(df.to_numpy(dtype=np.float64), channels, 'e' if species == 'e' else 'p'), index=df.index)
    # Without precipitation only the noise of the subtracted background is left: it has no temperature
    noise = np.median(np.abs(np.diff(m['energy_flux']))) if len(m) > 3 else 0.0
    weak = m['energy_flux'] < _FLOOR * noise
    m.loc[weak, ['temperature', 'mean_energy']] = np.nan
    m.loc[m['density'] <= 0, 'density'] = np.nan
    m.loc[m['energy_flux'] <= 0, 'energy_flux'] = np.nan
    m.attrs = about | {'range': (float(channels.min()), float(channels.max())), 'weak': float(weak.mean())}
    return m


def _measured_field(probe: str, trange: tuple):
    """(median |B|, where it comes from): MAG when it has data, else the IGRF model."""
    try:
        return float(np.nanmedian(load_product('mag', 'b', probe, trange, 'geo')['MAG']['Bt'])), "MAG"
    except LOAD_ERRORS:
        return model_field(probe, trange), "IGRF-14"


def _rows(moments: dict, b: float) -> tuple:
    """(rows on the field, rows on the particles) for the tables."""
    from sunearthlab.physics import electron_gyrofrequency, gyrofrequencies, gyroradius_km
    field = [("|B|", f"{b:,.0f} nT"), ("f<sub>ce</sub>", f"{electron_gyrofrequency(b) / 1e3:,.0f} kHz")]
    field += [(ION_LABELS[ion], f"{f:.3g} Hz") for ion, f in gyrofrequencies(b).items()]
    particles, pressure = [], 0.0
    for s, m in moments.items():
        name = _SPECIES[s][1]
        t = m['temperature'].median()
        particles += [(f"{name}: density, largest", f"{m['density'].max():.3g} cm⁻³"),
                      (f"{name}: temperature, median", f"{t:.3g} eV" if np.isfinite(t) else "no precipitation"),
                      (f"{name}: energy flux, largest", f"{m['energy_flux'].max():.3g} mW/m²")]
        if np.isfinite(t):
            radius = gyroradius_km(t, b, 'e' if s == 'e' else 'p')
            particles.append((f"{name}: gyroradius{'' if s == 'e' else ' of H⁺'}", f"{radius * 1e3:.3g} m"))
        pressure = max(pressure, float(m['pressure'].max()))
    if moments:
        particles.append(("Plasma β of these particles, at most", f"{pressure * 1e-9 / ((b * 1e-9) ** 2 / (8e-7 * np.pi)):.2g}"))
    return field, particles


def render_plasma_page(datasets: dict, info: dict):
    import pandas as pd
    from sunearthlab.plots import plot_stack
    if server_only(info):
        return
    bar = control_row()
    info = pick_context(bar, info, "pp_context")
    probe, trange = info['probe'], tuple(info['trange'])
    chosen = bar.pills("Particles", list(_SPECIES), selection_mode="multi", default=list(_SPECIES), key=widget_key("pp_species"),
                       format_func=lambda s: _SPECIES[s][1]) or list(_SPECIES)
    items = {s: request_item(_SPECIES[s][0], 'flux', probe, '', trange) for s in _SPECIES if s in chosen}
    if problems := mission().requests.problems(list(items.values())):
        show_problem("This interval is too long for the particle spectra", problems, st.warning)
        return
    moments, errors = {}, []
    with st.spinner("Loading the particle spectra"):
        prefetch(list(items.values()))
        for s in items:
            try:
                moments[s] = _moments(s, probe, trange)
            except LOAD_ERRORS as e:
                errors.append(explained(e, _SPECIES[s][1]))
        try:
            b, source = _measured_field(probe, trange)
        except LOAD_ERRORS as e:
            show_problem("The magnetic field at the spacecraft is not known", explained(e))
            return
    if errors:
        show_problem("Some particles are missing", errors, st.warning)
    show_notice(*moments.values())
    if moments:
        panels = []
        for key, ytitle, symbol in _PANELS:
            traces = [(f"{symbol}<sub>{s}</sub>", m.index, m[key].to_numpy(), _SPECIES[s][2]) for s, m in moments.items()
                      if np.isfinite(m[key]).any()]
            if traces:
                panels.append({'kind': 'lines', 'log': True, 'ytitle': ytitle, 'traces': traces})
        axis = pd.DataFrame(index=next(iter(moments.values())).index[:0])
        axis.attrs.update(probe=probe, trange=trange)
        title = interval_title(probe, "Precipitating particles", '', [pd.Timestamp(t) for t in trange])
        show_figure(plot_stack(panels, title=title, panel_height=150), "plasma", scope=f"{probe}/{trange[0]}", frame=axis, label=craft(probe))
    with details_area():
        field, particles = _rows(moments, b)
        c1, c2 = st.columns(2, gap="large")
        c1.markdown(table_html(field), unsafe_allow_html=True)
        c1.caption(f"|B| is the median of {source} in this interval.")
        if particles:
            c2.markdown(table_html(particles), unsafe_allow_html=True)
        st.info("These numbers describe electrons above about 40 eV and ions above 50 eV. Most of the plasma at this altitude is "
                "colder, and no public TRACERS product gives its density. The Alfvén speed, the inertial lengths and the energy "
                "cascade rate need that density or the flow velocity, so the app does not show them.")
        ranges = ", ".join(f"{_SPECIES[s][1].lower()} {m.attrs['range'][0]:.0f} eV to {m.attrs['range'][1] / 1e3:.3g} keV" for s, m in moments.items())
        show_notes(f"Integrals of the differential energy flux over the measured energies ({ranges}), for the same flux in every "
                   "direction and for protons among the ions. Ions below 50 eV are left out: they are cold ions of the ionosphere that the spacecraft "
                   "runs into at 7.6 km/s, seen once in each spin. The temperature is two thirds of the mean energy in the density. Energy "
                   "flux and mean energy are those of the particles coming down from one hemisphere. Means over 1 s. Temperature and "
                   f"mean energy are left out where the energy flux is below {_FLOOR:.0f} times its scatter: without precipitation only the noise "
                   "of the subtracted background is left.")
