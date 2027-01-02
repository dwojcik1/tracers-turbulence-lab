"""
Power Spectral Density, with the spectral ranges and the anisotropy of the magnetic fluctuations.
"""

from dataclasses import replace

import numpy as np
import streamlit as st

from sunearthlab.errors import DataError
from sunearthlab.physics import compute_psd_welch
from sunearthlab.ui.messages import show_problem
from sunearthlab.ui.timing import timed

from session.field import SPACECRAFT_KMS, gyro_marks, marks_note, model_field
from ui.controls import control_row, number_box, options_button, pick_dataset, pick_variable
from ui.datasets import (cadence_of, dataset_info, dataset_line, interval_title, is_magnitude, is_position,
                         probe_name, psd_unit, title_span, valid_datasets, var_label, variable_order,
                         vector_components)
from ui.notice import show_notice
from ui.plot_pages import beside_figure
from ui.plot_state import current, details_area, plot_suffix, show_figure, show_notes, widget_key
from ui.text import table_html


@st.cache_data(show_spinner=False, ttl=3600, max_entries=64)
def cached_psd(data, times):
    return compute_psd_welch(data, times)


def _psd_of(df, col):
    t = df.index.values.astype('datetime64[ns]')
    total = None
    for c in (vector_components(df) if col == "Trace" else [col]):
        r = cached_psd(df[c].values, t)
        total = r if total is None else replace(total, power=total.power + r.power)
    return total


# Slopes to look for: name -> index
_SLOPES = {"−1, energy-containing": -1.0, "−3/2, Iroshnikov–Kraichnan": -1.5, "−5/3, Kolmogorov": -5 / 3,
           "−2, along the field": -2.0, "−7/3, kinetic Alfvén waves": -7 / 3,
           "−8/3, intermittent kinetic Alfvén waves": -8 / 3, "Other": None}


@st.cache_data(show_spinner=False, ttl=3600, max_entries=64)
def _clean_spectrum(f: np.ndarray, p: np.ndarray):
    from sunearthlab.physics import without_lines
    return without_lines(f, p)


@st.cache_data(show_spinner=False, ttl=3600, max_entries=16)
def _corr_freq(df, col):
    """1/(2π τ_c), below which the fluctuations are not correlated any more; None when the interval is too short for it."""
    from sunearthlab.physics import correlation_time
    x = df[vector_components(df) if col == "Trace" else [col]].to_numpy(dtype=np.float64)
    tau = correlation_time(x, cadence_of(df))
    return 1.0 / (2 * np.pi * tau) if np.isfinite(tau) and tau > 0 else None


def _manual_ranges(place, f, p, lo: float, hi: float, name: str) -> list:
    """Ranges typed by the user: a column with two boxes for each. They start with the automatic ranges."""
    from sunearthlab.physics import spectral_breaks
    limits = float(f[0]), float(f[-1])
    found = spectral_breaks(f, p, max_ranges=3, f_lo=lo, f_hi=hi)
    n = place.selectbox("Number of Ranges", [1, 2, 3, 4, 5], index=max(0, len(found) - 1), key=widget_key(f"psd_n_{name}"), width=160)
    start = spectral_breaks(f, p, max_ranges=int(n), min_slope_change=0.0, f_lo=lo, f_hi=hi)
    if len(start) != n:              # not that many ranges in this spectrum: equal parts
        edges = np.geomspace(lo, hi, n + 1)
        start = list(zip(edges[:-1], edges[1:]))
    row, out = control_row("ranges"), []
    for i, (a, b) in enumerate(start):
        column = row.container(width=170)
        a = number_box(column, f"Range {i + 1} from", widget_key(f"psd_{n}_{i}a_{name}"), *limits, a, "Hz", 170)
        b = number_box(column, f"Range {i + 1} to", widget_key(f"psd_{n}_{i}b_{name}"), *limits, b, "Hz", 170)
        if a < b:
            out.append((a, b))
        else:
            st.error(f"Range {i + 1}: the first frequency must be below the second. This range is left out until then.")
    return sorted(out)


def render_psd_analysis(datasets: dict, info: dict, subsample_pts: int):
    from sunearthlab.physics import spectral_breaks, fit_range, fit_limits, noise_onset, find_target_alpha_range
    from mission import noise_of
    from sunearthlab.plots import psd_ranges_plot
    valid = valid_datasets(datasets)
    keys = sorted(valid, key=lambda k: (valid[k].attrs.get('label') not in ('δB', 'B', 'δE'), is_position(valid[k])))
    bar = control_row()
    key = pick_dataset(bar, keys, "psd_dataset")
    df = valid[key]
    show_notice(df)
    info = dataset_info(df, info)
    col = pick_variable(bar, df, "psd_col", variable_order(df, "Trace"), len(keys))
    try:
        with timed("PSD"):
            psd = _psd_of(df, col)
    except DataError as e:
        show_problem("There is no spectrum of this variable", e)
        return
    f, p = psd.frequencies, psd.power
    ok = (f > 0) & (f >= df.attrs.get('lowest_hz', 0)) & np.isfinite(p) & (p > 0)      # below it the wave sensors are filtered
    f, p = f[ok], p[ok]
    if len(f) < 10:
        st.error("Too few frequencies for a spectrum. Load a longer interval.")
        return
    instrument = df.attrs.get('instrument', '')
    parts = len(vector_components(df)) if col == "Trace" else 1
    noise = noise_of(instrument, f, parts)
    # Fits leave out interference lines such as the spin tone
    ff, pp = _clean_spectrum(f, p)
    lo0, hi0, why = fit_limits(ff, pp, psd.sampling_frequency / 2, noise_of(instrument, ff, parts),
                               waves=instrument in ('MSC', 'EFI'))

    only_noise = noise_onset(ff, pp, noise_of(instrument, ff, parts)) < 3 * lo0
    marks = gyro_marks(info)
    name = f"{key}_{col}"
    row = control_row("fit")
    mode = row.segmented_control("Spectral Ranges", ["Automatic", "Manual", "Find a Slope", "None"],
                                 default="Automatic", key=widget_key("psd_fit_mode"), required=True)
    ranges, target = [], None
    if mode == "Automatic":
        k = row.selectbox("Up to N Ranges", [1, 2, 3, 4, 5], index=2, key=widget_key("psd_nranges"), width=160,
                          help="The number that describes the spectrum best is chosen, up to N. Neighboring ranges "
                               "differ by at least 0.4 in slope.")
        lo = number_box(row, "Fit from", widget_key(f"psd_lo_{name}"), f[0], f[-1], lo0, "Hz", 120)
        hi = number_box(row, "Fit to", widget_key(f"psd_hi_{name}"), f[0], f[-1], hi0, "Hz", 120,
                        help=f"Starts at {why}. Raise it to fit more of the spectrum.")
        chosen = any(st.session_state.get(k) != st.session_state.get(f"_first_{k}")
                     for k in (widget_key(f"psd_lo_{name}"), widget_key(f"psd_hi_{name}")))
        if only_noise and not chosen:
            st.warning("This spectrum lies within 3 times the quiet level of the instrument, so its slopes would describe the "
                       "instrument and not the plasma. No ranges are fitted. To fit them anyway, change Fit from or Fit to.")
        elif lo < hi:
            ranges = spectral_breaks(ff, pp, max_ranges=int(k), f_lo=lo, f_hi=hi)
            if not ranges:
                st.error("The spectrum has too few points between these frequencies. Lower Fit from or raise Fit to.")
        else:
            st.error("No ranges are fitted: Fit from must be below Fit to. Change one of them.")
    elif mode == "Manual":
        ranges = _manual_ranges(row, ff, pp, lo0, hi0, name)
    elif mode == "Find a Slope":
        target = row.selectbox("Slope α", list(_SLOPES), index=2, key=widget_key("psd_slope"), width=270)
        alpha_t = _SLOPES[target]
        if alpha_t is None:
            alpha_t = row.number_input("α", -8.0, 2.0, -5 / 3, 0.1, format="%.2f", key=widget_key("psd_target_alpha"), width=120)
        within = row.number_input("Within ±", 0.05, 0.5, 0.1, 0.05, format="%.2f", key=widget_key("psd_target_tol"), width=120,
                                  help="Finds the widest part of the spectrum, at least 0.3 decades, whose fitted "
                                       "index is this close to α")
        inside = (ff >= lo0) & (ff <= hi0)
        try:
            a, b, _ = find_target_alpha_range(ff[inside], pp[inside], alpha_t, within)
            ranges = [(float(a), float(b))]
        except DataError as e:
            show_problem("This slope was not found", e, st.info)
    with options_button(row):
        mark = st.checkbox("Gyrofrequencies and Noise", value=True, key=widget_key("pp_mark"),
                           help="Gyrofrequencies of O⁺, He⁺ and H⁺, the quiet level of the instrument and, for MAG, 1/2πτ_c with the "
                                "correlation time τ_c")
        refs = st.checkbox("Reference Slopes", key=widget_key("psd_refs"), help="−5/3 and −8/3 guide lines")

    fits = []
    for lo, hi in ranges:
        try:
            a, err, amp = fit_range(ff, pp, lo, hi)
        except DataError as e:
            show_problem(f"Not fitted: {lo:.3g} to {hi:.3g} Hz", e, st.warning)
            continue
        fits.append(dict(lo=lo, hi=hi, alpha=a, err=err, amp=amp))
    for i, fit in enumerate(fits):
        fit['name'] = f"Slope near {target.split(',')[0]}" if target and target != "Other" else "Fit" if target else \
            f"Range {i + 1}"
    scales = marks if mark else []
    if mark and instrument in ('MAG', 'MAGIC') and (f_corr := _corr_freq(df, col)) and f_corr > f[0]:
        scales = [('1/2πτ<sub>c</sub>', f_corr)] + scales
    probe = probe_name(df, info)
    coord = df.attrs.get('coord', '') if df.attrs.get('kind') == 'vector' and not is_magnitude(df, col) else ''
    title = interval_title(probe, f"{instrument or key} {var_label(df, col)}", coord, title_span(df))
    show_figure(psd_ranges_plot(f, p, psd_unit(df.attrs.get('unit', '')), fits, scales=scales, title=title, show_refs=refs,
                                noise=noise if mark else None, noise_name='Quiet level'), "psd", scope=f"{key}/{col}",
                label=f"{key}, {var_label(df, col)}")
    with details_area():
        _psd_details(key, df, info, marks, psd, fits, (float(f[0]), float(f[-1])), len(f) - len(ff))
    if df.attrs.get('label') == 'δB' and df.attrs.get('coord') == 'FAC' and info.get('trange'):
        with current.stage.under[current.plot]:
            box = st.expander("Anisotropy of δB", key=widget_key("psd_aniso"), on_change="rerun")
            if box.open:
                with box:
                    _render_anisotropy(df, info, scales, probe, float(f[0]))


def _psd_details(key, df, info, marks, psd, fits, limits, lines: int):
    """Fitted ranges and how the spectrum was made, beside the figure."""
    from sunearthlab.plots import RANGE_COLORS, minus
    if fits:
        rows = ""
        for i, x in enumerate(fits):
            rows += (f"<tr><td><i style='background:{RANGE_COLORS[i % 5]}'></i>{x['name']}"
                     f"<small>{x['lo']:.3g} to {x['hi']:.3g} Hz, {np.log10(x['hi'] / x['lo']):.1f} decades</small></td>"
                     f"<td>{minus(x['alpha'])} ± {x['err']:.2f}</td></tr>")
        st.markdown(f"<table class='lab-fits'><tr><th>Range</th><th>Slope α</th></tr>{rows}</table>",
                    unsafe_allow_html=True)
        breaks = [b['lo'] for a, b in zip(fits, fits[1:]) if b['lo'] <= a['hi'] * 1.02]
        if breaks:
            st.caption("Breaks: " + ", ".join(f"{b:.3g} Hz" for b in breaks))
    if marks:
        st.caption(marks_note(info, marks))
    if info.get('probe'):
        st.caption(f"The spacecraft moves at {SPACECRAFT_KMS} km/s, faster than most of the plasma drifts here. A structure at "
                   f"rest that it crosses appears at f = {SPACECRAFT_KMS} km/s / λ: 1 Hz means {SPACECRAFT_KMS} km. Waves do not "
                   "follow this rule, and a spectrum alone does not tell the two apart.")
    coord = df.attrs.get('coord', '') if df.attrs.get('kind') == 'vector' else ''
    st.caption(f"{dataset_line(key, df, info)}{f', {coord}' if coord else ''}")
    sensor = {'MAG': " MAG: a tone at the spin frequency, 0.17 Hz, remains in some intervals.",
              'MSC': " MSC: divided by the response of the sensor in the L2 files. Between 3 and 7 Hz it gives 0.9 to 1.5 times the power of "
                     "MAG in four passes; below 3 Hz the sensor is too insensitive and the data are filtered out.",
              'EFI': " EFI: divided by the response of the sensor in the L2 files, filtered below 8 Hz. The axes turn with "
                     "the spacecraft, so the sum of both components is the better choice."}.get(df.attrs.get('instrument'), "")
    show_notes(f"Welch (1967) method: Hann window, {psd.nperseg:,}-sample segments overlapping by half, "
               f"{psd.n_segments:,} averaged, sampling {psd.sampling_frequency:.4g} Hz, resolution "
               f"Δf = {psd.sampling_frequency / psd.nperseg:.3g} Hz, {limits[0]:.3g} to {limits[1]:.3g} Hz."
               + (" Ranges are fitted on the spectrum averaged in 20 log-spaced bins per decade, so every decade weighs the "
                  "same; ± is the standard error of the slope. Breaks sit where neighboring lines cross. Lines more than 6 "
                  f"times above their surroundings are left out of the fit ({lines} point{'s' if lines != 1 else ''} here) but are "
                  "drawn. The automatic fit ends at 0.75 of the Nyquist frequency, or where the spectrum is within 3 times the "
                  "instrument noise. For MSC and EFI it also ends at the minimum below a separate emission, such as hiss. The noise is the quiet level measured for this app in the public data of TRACERS 2, not a "
                  "value of the instrument teams." if fits else "")
               + sensor + " The ranges are only numbered: naming them needs the plasma density and temperature, which TRACERS "
               "does not publish yet.")


def _render_anisotropy(df, info, scales, probe, lowest: float):
    import plotly.graph_objects as go
    from sunearthlab.physics import anisotropy_in_field_frame, log_bin_spectrum
    from sunearthlab.plots import lab_style, auto_legend, PSD_WIDTH
    a = anisotropy_in_field_frame(df[vector_components(df)].to_numpy(dtype=np.float64), model_field(probe, tuple(info['trange'])))
    rows = [("Variance anisotropy σ²<sub>⊥</sub>/σ²<sub>∥</sub>", f"{a['A']:.3g}"),
            ("Compressibility σ²<sub>∥</sub>/Σσ²", f"{a['C']:.3g}"), ("δB, RMS", f"{a['dB']:.3g} nT"),
            ("δB/B₀", f"{a['dB_B0']:.3g}")]
    left, right = beside_figure(PSD_WIDTH, f"aniso{plot_suffix()}")
    right.markdown(table_html(rows), unsafe_allow_html=True)
    right.caption("In field-aligned coordinates, z along the IGRF field B₀. σ²⊥/σ²∥ is 2 for isotropic fluctuations and ≫ 2 "
                  "for transverse ones, such as Alfvén waves and field-aligned currents. The compressibility is near 0 for "
                  "them and rises with compressive content.")
    t = df.index.values.astype('datetime64[ns]')
    px, py, pz = (cached_psd(df[c].values, t) for c in vector_components(df))
    f, p_perp = px.frequencies, px.power + py.power
    ok = (f > 0) & (f >= lowest) & (pz.power > 0) & (p_perp > 0)
    lf, lpar = log_bin_spectrum(f[ok], pz.power[ok])
    _, lperp = log_bin_spectrum(f[ok], p_perp[ok])
    fb = 10 ** lf
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fb, y=10 ** (lperp - lpar), mode='lines', name="P<sub>⊥</sub>/P<sub>∥</sub>",
                             line=dict(color='black', width=2)))
    fig.add_trace(go.Scatter(x=fb, y=10 ** lpar / (10 ** lpar + 10 ** lperp), mode='lines',
                             name="P<sub>∥</sub>/(P<sub>∥</sub> + P<sub>⊥</sub>)", line=dict(color='#d62728', width=1.6)))
    fig.add_hline(y=2, line=dict(color='#888', dash='dash', width=1))
    for lbl, fv in scales:
        if fb[0] <= fv <= fb[-1]:
            fig.add_vline(x=fv, line=dict(color='#888', dash='dot', width=1))
            fig.add_annotation(x=np.log10(fv), y=1, xref='x', yref='paper', text=lbl, showarrow=False,
                               yanchor='bottom', font=dict(size=12, color='#555'))
    lab_style(fig, height=460, xtitle="Frequency [Hz]", ytitle="Ratio", logx=True, logy=True,
              title=interval_title(probe, "Anisotropy of δB", 'FAC', title_span(df)))
    fig.update_yaxes(dtick='D2')
    fig.update_layout(width=PSD_WIDTH, title_font_size=16)
    with left:
        show_figure(auto_legend(fig, width=PSD_WIDTH), "anisotropy", scope=f"{probe}/FAC", alone=True)
    right.caption("P⊥/P∥ above 2 (dashed): transverse fluctuations dominate at that frequency. Where the parallel component "
                  "reaches the noise of the instrument, the ratio falls towards 2 for that reason alone.")
