"""
Messages for the user: what happened, why, and what to do about it.
"""

import logging
import traceback
from contextlib import contextmanager
from pathlib import Path

import streamlit as st

from errors import DataError, problem_text
from tracers_data import INSTRUMENTS

ISSUES_URL = "https://github.com/dwojcik1/tracers-turbulence-lab/issues"
log = logging.getLogger(__name__)


def show_problem(what: str, causes, box=None):
    """An expected error, in a red box or in the box given (st.warning, st.info)."""
    (box or st.error)(problem_text(what, causes))


def show_notice(*frames):
    """One line for each instrument with what to know before using its data."""
    lines = {}
    for df in frames:
        if (inst := INSTRUMENTS.get(df.attrs.get('inst'))) and inst.notice:
            n = df.attrs.get('clipped', 0)
            lines[f"{inst.short}{' level 3' if inst.level == 'L3' else ''}: {inst.notice}."
                  + (f" Peaks are cut off at the limit of the sensor in {n} packet{'s' if n != 1 else ''} of 0.5 s." if n else "")] = None
    for line in lines:
        st.caption(f":material/warning: {line}")


@contextmanager
def guarded(place: str):
    """Show what goes wrong in a part of the app, and keep the rest of it running."""
    try:
        yield
    except DataError as e:
        show_problem(f"{place} cannot be shown", e)
    except Exception as e:       # a bug: shown and logged, never hidden
        log.exception("%s failed", place)
        root = Path(__file__).parents[1]
        steps = [f"{Path(f.filename).relative_to(root)}:{f.lineno} {f.name}" for f in traceback.extract_tb(e.__traceback__)
                 if root in Path(f.filename).parents and 'site-packages' not in f.filename]
        st.error(f"**{place} stopped because of a mistake in this app**\n\nWhy: an error that the app does not expect, "
                 f"{type(e).__name__}. Your data and your request are not the cause.\n\nWhat to do: change the last setting "
                 "back, or open another page; the loaded data are still here. If it happens again, please "
                 f"[report it]({ISSUES_URL}) with the lines below and the address of this page.")
        st.code("\n".join([f"{type(e).__name__}: {e}"] + steps[-6:]), language=None, wrap_lines=True)
