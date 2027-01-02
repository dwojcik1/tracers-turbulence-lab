"""
What a loaded dataset is: its kind, components, units and names for titles, legends and buttons.
"""

import re

import numpy as np
import streamlit as st

from sunearthlab.sources import NAMES

from tracers_data import INSTRUMENTS, craft, product_label

_MAGNITUDES = ('bt', 'et', 'vt', 't')


def is_magnitude(df, col) -> bool:
    """The magnitude column of a vector."""
    return df.attrs.get('kind') == 'vector' and str(col).lower() in _MAGNITUDES


def is_position(df) -> bool:
    return df.attrs.get('inst') == 'orbit'


def dataset_info(df, info: dict) -> dict:
    """Spacecraft and interval of one dataset (none for an uploaded file)."""
    return {'probe': df.attrs.get('probe', ''), 'trange': df.attrs.get('trange'), 'file': info.get('file')}


def probe_name(df, info) -> str:
    return str(getattr(df, 'attrs', {}).get('probe') or info.get('probe', ''))


def interval_title(probe, label, coord, index) -> str:
    a, b = index[0], index[-1]
    sc = craft(probe)
    if a.date() == b.date():
        parts = (sc, label, coord, a.strftime('%d %B %Y'), f"{a:%H:%M:%S} – {b:%H:%M:%S}")
    else:
        parts = (sc, label, coord, f"{a:%d %b %Y %H:%M} – {b:%d %b %Y %H:%M}")
    return " | ".join(p for p in parts if p)


def title_span(df, tr=None) -> list:
    """First and last time for a title: the requested interval where the data fill it to within 1 % or 10 s."""
    import pandas as pd
    a, b = df.index[0], df.index[-1]
    if tr := tr or df.attrs.get('trange'):
        a0, b0 = (pd.Timestamp(t) for t in tr)
        near = max(pd.Timedelta(seconds=10), (b0 - a0) / 100)
        a, b = a0 if abs(a - a0) <= near else a, b0 if abs(b - b0) <= near else b
    return [a, b]


def psd_unit(unit: str) -> str:
    if not unit:
        return "a.u."
    return f"{unit}²/Hz" if unit.isalpha() else f"({unit})²/Hz"


def cadence_of(df) -> float:
    return float(np.median(np.diff(df.index.values[:20_000]).astype('int64')) / 1e9) if len(df) > 1 else float('nan')


def dataset_line(key, df, info) -> str:
    probe = probe_name(df, info)
    instr = df.attrs.get('instrument', str(key).split()[0])
    dt = cadence_of(df)
    cadence = f"{1 / dt:.4g} samples/s" if dt and dt <= 1 else f"one sample every {dt:.3g} s"
    if instr == 'CDF':
        return f"{key} from {info.get('file', 'the uploaded file')}, {cadence}, {len(df):,} samples"
    inst, where = df.attrs.get('inst'), df.attrs.get('source')
    product = product_label(inst, df.attrs.get('product', '')) if inst in INSTRUMENTS else ''
    level = f"level {df.attrs['level']}" if df.attrs.get('level') else ''
    return ", ".join(x for x in (craft(probe), instr, product[:1].lower() + product[1:] if product[:3] != 'ROI' else product,
                                 level, cadence, f"{len(df):,} samples", f"from {NAMES[where]}" if where else '') if x)


def valid_datasets(datasets: dict) -> dict:
    import pandas as pd
    return {k: v for k, v in datasets.items() if isinstance(v, pd.DataFrame) and not v.empty}


def line_datasets(datasets: dict) -> dict:
    return {k: v for k, v in valid_datasets(datasets).items() if v.attrs.get('kind') != 'spectrogram'}


def vector_components(df) -> list:
    return [c for c in df.columns if str(c).lower() not in ('bt', 'et', 'vt', 'r', 't') and df.attrs.get('kind') == 'vector'][:3]


def col_name(df, col) -> str:
    """Name of a column as plain text, for tables."""
    return re.sub(r'<sub>(.*?)</sub>', r'_\1', column_symbol(df, col))


def column_symbol(df, col) -> str:
    """Name of a column in a legend, with real subscripts."""
    from sunearthlab.plots import symbol
    return symbol(col, str(df.attrs.get('label') or ''), df.attrs.get('kind', 'scalar'))


def var_label(df, col) -> str:
    return f"trace of {df.attrs.get('label') or 'the vector'}" if col in ("Trace", "Vector") else column_symbol(df, col)


def button_name(df, col) -> str:
    """Name of a variable on a selector button, set as math: B<sub>x</sub> -> $B_{x}$."""
    if col == "Trace":
        return "Trace (sum of components)"
    if col == "Vector":
        return "Vector (all components)"
    name = column_symbol(df, col)
    if '<sub>' not in name:
        return f"${name}$".replace('δ', '\\delta ') if name.startswith('|') else name.replace('_', '\\_')
    return "$" + re.sub(r'<sub>(.*?)</sub>', r'_{\1}', name).replace('δ', '\\delta ') + "$"


def variable_order(df, extra: str = '') -> list:
    """The variables to choose from, the most useful first. A full field starts with its magnitude. A perturbation starts
    with the sum over its components (extra): its magnitude mixes their fluctuations."""
    cols = list(df.columns)
    total = [c for c in cols if is_magnitude(df, c)]
    rest = [c for c in cols if c not in total]
    more = [extra] if extra and len(vector_components(df)) >= 2 else []
    return more + rest + total if str(df.attrs.get('label')).startswith('δ') else total + rest + more


@st.cache_data(show_spinner=False, ttl=3600, max_entries=32)
def interval_statistics(values: np.ndarray, dt: float):
    from sunearthlab.physics import extended_statistics
    return extended_statistics(values, dt)
