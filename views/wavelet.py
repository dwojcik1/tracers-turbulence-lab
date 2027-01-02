"""
Wavelet Spectrogram.
"""

import re

import numpy as np
import streamlit as st


from session.field import gyro_marks
from ui.controls import control_row, number_box, options_button, pick_dataset, pick_variable
from ui.datasets import (column_symbol, dataset_info, dataset_line, interval_title, is_magnitude, is_position,
                         line_datasets, probe_name, psd_unit, title_span, var_label, variable_order,
                         vector_components)
from ui.drawing import on_uniform_grid, subsampled
from ui.notice import show_notice
from ui.plot_state import details_area, show_figure, show_notes, widget_key


MAX_SAMPLES, MAX_COLUMNS = 1 << 20, 4000


@st.cache_data(show_spinner=False, ttl=3600, max_entries=8)
def _wavelet(values: np.ndarray, dt: float, f_lo: float, f_hi: float, n_freq: int, step: int):
    """(frequencies, power, cone of influence), the power averaged over step samples. Done for a few frequencies at a time:
    the power of a whole pass of wave data at every sample would not fit in memory."""
    from sunearthlab.physics import morlet_cwt_power, cone_of_influence
    freqs = np.logspace(np.log10(f_lo), np.log10(f_hi), n_freq)
    n = len(values) // step
    power = [morlet_cwt_power(values, dt, freqs[a:a + 4])[:, :n * step].reshape(-1, n, step).mean(axis=2)
             for a in range(0, n_freq, 4)]
    return freqs, np.concatenate(power), cone_of_influence(len(values), dt)[:n * step:step]


def _wavelet_input(df, cols):
    """(times, values, dt, block) on a uniform grid, averaged in blocks so that at most MAX_SAMPLES remain."""
    import warnings
    import pandas as pd
    _, grid, dt = on_uniform_grid(df, cols)
    factor = int(np.ceil(len(grid) / MAX_SAMPLES))
    if factor > 1:
        n = len(grid) // factor * factor
        with np.errstate(invalid='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            values = np.nanmean(grid[:n].reshape(-1, factor, len(cols)), axis=1)
    else:
        values = grid
    t0 = df.index.values[0].astype('datetime64[ns]').astype('int64')
    times = pd.to_datetime(t0 + (np.arange(len(values)) * factor + (factor - 1) / 2) * dt * 1e9)
    return times, np.ascontiguousarray(values, dtype=np.float64), float(dt * factor), factor


def _in_long_gap(missing: np.ndarray, longest: int = 3) -> np.ndarray:
    """Samples in runs of more than longest missing ones. Shorter runs are interpolated, as where the data rate is
    lower for a part of the interval."""
    edges = np.flatnonzero(np.diff(np.r_[False, missing, False].astype(np.int8)))
    out = np.zeros(len(missing), dtype=bool)
    for a, b in zip(edges[::2], edges[1::2]):
        out[a:b] = b - a > longest
    return out


def _marks_text(marks: list, f_lo: float, f_hi: float) -> str:
    """Values of the marked frequencies, and which of them lie outside the plot."""
    plain = lambda lbl: re.sub(r'<sub>(.*?)</sub>', r'_\1', lbl)
    inside = [f"{plain(lbl)} {f:.3g} Hz" for lbl, f in marks if f_lo <= f <= f_hi]
    outside = [f"{plain(lbl)} {f:.3g} Hz" for lbl, f in marks if not f_lo <= f <= f_hi]
    return " ".join(x for x in (f"Marked: {', '.join(inside)}." if inside else "",
                                f"Outside the frequency range shown: {', '.join(outside)}." if outside else "") if x)


def render_wavelet_analysis(datasets: dict, info: dict, subsample_pts: int):
    from sunearthlab.plots import wavelet_figure, COMPONENT_COLORS
    lines = {k: v for k, v in line_datasets(datasets).items() if not is_position(v)}
    if not lines:
        st.info("The wavelet spectrogram needs a time series, such as δB or δE. Load one on the Load Data page.")
        return
    keys = sorted(lines, key=lambda k: (lines[k].attrs.get('label') not in ('δB', 'B', 'δE'), k))
    bar = control_row()
    key = pick_dataset(bar, keys, "wav_dataset")
    df = lines[key]
    show_notice(df)
    info = dataset_info(df, info)
    comps = vector_components(df)
    col = pick_variable(bar, df, "wav_col", variable_order(df, "Trace"), len(keys))
    cols = comps if col == "Trace" else [col]
    times, values, dt, factor = _wavelet_input(df, cols)
    duration = len(values) * dt
    f_nyq = 0.5 / dt
    if len(values) < 32:
        st.error(f"Only {len(values)} samples: the wavelet transform needs at least 32. Load a longer interval.")
        return
    floor = max(1 / duration, df.attrs.get('lowest_hz', 0))          # below it the wave sensors are filtered
    f_lo = number_box(bar, "Lowest", widget_key(f"wav_flo_{key}"), floor, f_nyq, max(4 / duration, floor), "Hz", 130)
    f_hi = number_box(bar, "Highest", widget_key(f"wav_fhi_{key}"), floor, f_nyq, f_nyq * 0.8, "Hz", 130)
    with options_button(bar):
        with_series = st.checkbox("Time Series Above", value=True, key=widget_key("wav_series"))
        mark = st.checkbox("Mark the Ion Gyrofrequencies", value=True, key=widget_key("wav_mark"))
        normalize = st.checkbox("Relative to Mean", key=widget_key("wav_norm"),
                                help="Divide each frequency by its time average, so short wave bursts stand out")
        n_freq = st.number_input("Number of Frequencies", 30, 160, 80, 10, key=widget_key("wav_nf"))
    if f_hi <= f_lo:
        st.error("The highest frequency must be above the lowest. Change Lowest or Highest.")
        return
    with st.spinner("Computing the wavelet transform"):
        step = int(np.ceil(len(values) / MAX_COLUMNS))
        freqs, power, coi = _wavelet(values, dt, float(f_lo), float(f_hi), int(n_freq), step)
    gap = _in_long_gap(~np.all(np.isfinite(values), axis=1))
    gap = gap[:len(gap) // step * step].reshape(-1, step).any(axis=1)
    times = times[step // 2::step][:len(gap)]
    if gap.any():
        power = power.copy()
        power[:, gap] = np.nan
    marks = gyro_marks(info) if mark else []
    plot_df = subsampled(key, df, min(subsample_pts, 20_000))
    series_cols = [c for c in df.columns if c in cols or is_magnitude(df, c)]
    series = [(column_symbol(df, c), plot_df[c],
               '#000000' if is_magnitude(df, c) else COMPONENT_COLORS[i % 3])
              for i, c in enumerate(series_cols)]
    probe = probe_name(df, info)
    coord = df.attrs.get('coord', '') if df.attrs.get('kind') == 'vector' and not is_magnitude(df, col) else ''
    fig = wavelet_figure(times, freqs, power, coi, series=series if with_series else None,
                         series_label=f"{df.attrs.get('label', key)} {coord}".strip(), unit=df.attrs.get('unit', ''),
                         psd_units=psd_unit(df.attrs.get('unit', '')), marks=marks, normalize=normalize,
                         title=interval_title(probe, f"{df.attrs.get('instrument', key)} {var_label(df, col)}",
                                              coord, title_span(df)))
    show_figure(fig, "wavelet", scope=f"{key}/{col}{'/relative' if normalize else ''}", frame=df)
    with details_area():
        st.caption(" ".join(x for x in (_marks_text(marks, float(f_lo), float(f_hi)) if marks else "",
                                        dataset_line(key, df, info)) if x))
        show_notes(f"Morlet wavelet (ω₀ = 6, Torrence and Compo 1998), {len(freqs)} log-spaced frequencies. Power is "
                   "scaled to a one-sided PSD (2Δt|W|²), comparable with the Welch spectrum. Pale area: cone of "
                   "influence; data gaps are left blank."
                   + (f" Data averaged in blocks of {factor} samples to {1 / dt:.4g} samples/s before the transform."
                      if factor > 1 else ""))
