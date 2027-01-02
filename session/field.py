"""
The main field of the Earth at the spacecraft, and the gyrofrequencies of the ions in it.
"""

import numpy as np
import streamlit as st

from sunearthlab.errors import LOAD_ERRORS

ION_LABELS = {'O+': 'f<sub>cO⁺</sub>', 'He+': 'f<sub>cHe⁺</sub>', 'H+': 'f<sub>cH⁺</sub>'}
SPACECRAFT_KMS = 7.6         # speed of the spacecraft along its orbit


@st.cache_data(show_spinner=False, ttl=6 * 3600, max_entries=64)
def model_field(probe: str, trange: tuple) -> float:
    """Median of |B| in nT from IGRF-14 along the orbit in an interval."""
    from sunearthlab.physics import igrf_nec
    from tracers_data import positions, R_E_KM
    pos = positions(probe, trange[0], trange[1], 'geo')
    b = igrf_nec(pos.index.values, pos[['X', 'Y', 'Z']].to_numpy() * R_E_KM)
    return float(np.median(np.linalg.norm(b, axis=1)))


def gyro_marks(info: dict) -> list:
    """[(label, frequency)] of the O⁺, He⁺ and H⁺ gyrofrequencies, or [] for an uploaded file or without an orbit."""
    from sunearthlab.physics import gyrofrequencies
    if not info.get('probe') or not info.get('trange'):
        return []
    try:
        b = model_field(info['probe'], tuple(info['trange']))
    except LOAD_ERRORS:
        return []
    return [(ION_LABELS[ion], f) for ion, f in gyrofrequencies(b).items()]


def marks_note(info: dict, marks: list) -> str:
    """The marked frequencies in words, with the field they follow from."""
    if not marks:
        return ""
    names = {v: k.replace('+', '⁺') for k, v in ION_LABELS.items()}
    return (f"Ion gyrofrequencies for |B| = {model_field(info['probe'], tuple(info['trange'])):,.0f} nT (IGRF-14 at the "
            "spacecraft): " + ", ".join(f"{names[label]} {f:.3g} Hz" for label, f in marks) + ".")
