"""
Load Data, the first page.
"""

import streamlit as st

from session.request import go_to, request_summary
from tracers_data import SPACECRAFT
from ui.orbit_form import render_orbit_form
from ui.request_form import render_tracers_form
from ui.upload_form import render_upload_form

APP_NAME = "TRACERS Turbulence Lab"
APP_LEDE = (
    "Turbulence diagnostics for data of NASA's TRACERS mission, two spacecraft that cross the polar cusps in low Earth orbit. "
    "Choose an instrument and a pass, then open any page in the sidebar."
)


@st.cache_resource(show_spinner=False)
def _last_updated() -> str:
    """Date of the deployed version: the last commit, else the newest source file."""
    import subprocess
    from datetime import date
    from pathlib import Path
    here = Path(__file__).parents[1]
    try:
        out = subprocess.run(['git', 'log', '-1', '--format=%cs'], cwd=here, capture_output=True, text=True,
                             timeout=5).stdout.strip()
        d = date.fromisoformat(out)
    except (OSError, subprocess.SubprocessError, ValueError):       # no git, or not a repository
        d = date.fromtimestamp(max(f.stat().st_mtime for d in ('.', 'session', 'ui', 'views')
                                   for f in (here / d).glob('*.py')))
    return f"{d.day} {d:%B %Y}"


def render_data_loader():
    from datetime import date, time as dtime
    st.container(key="home_head").markdown(f"# {APP_NAME}")
    st.markdown(f"<p class='lede'>{APP_LEDE}</p>", unsafe_allow_html=True)

    req = st.session_state.get('request')
    if st.session_state.get('data_loaded') and req:
        products, sc, when = request_summary(req)
        c1, c2 = st.columns([5, 2], vertical_alignment="center")
        c1.markdown(f"<div class='loaded-banner'><span>Loaded</span> {', '.join(x for x in (products, sc, when) if x)}"
                    "</div>", unsafe_allow_html=True)
        if c2.button("Back to Analysis", width="stretch"):
            go_to('ts')

    defaults = {"probes": ['2'], "level": 'L2', "inst_key": 'mag', "start_date": date(2025, 12, 22), "end_date": date(2025, 12, 22),
                "start_time": dtime(20, 9, 28), "end_time": dtime(20, 16, 8), "orb_probes": list(SPACECRAFT)}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)

    mode = st.segmented_control(
        "Start With", ["Load TRACERS Data", "Plot Orbits", "Upload CDF File"],
        default="Load TRACERS Data", key="start_mode", label_visibility="collapsed",
    ) or "Load TRACERS Data"
    if mode == "Load TRACERS Data":
        render_tracers_form()
    elif mode == "Plot Orbits":
        render_orbit_form()
    else:
        render_upload_form()

    st.markdown(
        f"""
        <div class="ack">
            We thank the TRACERS mission team, led by the University of Iowa and supported by NASA's Heliophysics Explorers
            Program, for the data used here, which are obtained from CDAWeb, the SPDF archive and the TRACERS portal.
            <a href="https://doi.org/10.1007/s11214-025-01184-4" target="_blank">Miles et al. 2025, Space Sci. Rev.</a>
            <p class="author">Built by <a href="https://dwojcik1.github.io" target="_blank">Dariusz A. Wójcik</a>.
            Last updated {_last_updated()}.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_citation()


APP_URL = "https://tracers-turbulence-lab.streamlit.app"
SOURCE_URL = "https://github.com/dwojcik1/tracers-turbulence-lab"
APP_DOI = ""        # the DOI of all versions from Zenodo, once there is one, for example 10.5281/zenodo.1234567


def _render_citation():
    """How to cite the app, folded at the bottom of the first page."""
    year = _last_updated()[-4:]
    link = f"https://doi.org/{APP_DOI}" if APP_DOI else APP_URL
    field = f"  doi     = {{{APP_DOI}}},\n" if APP_DOI else ""
    with st.expander("How to Cite This App", icon=":material/format_quote:", type="compact", key="quiet_cite"):
        st.caption("Reference")
        st.code(f"Wójcik, D. A. ({year}). {APP_NAME} [Computer software]. {link}", language=None, wrap_lines=True)
        st.caption("Sentence for the acknowledgements, methods or data availability section")
        st.code(f"Figures and analysis were made with the {APP_NAME} (Wójcik, {year}; {link}), which reads TRACERS data "
                "from CDAWeb, SPDF and the TRACERS portal of the University of Iowa.", language=None, wrap_lines=True)
        st.caption("BibTeX")
        st.code(f"@software{{wojcik_tracers_turbulence_lab,\n  author  = {{W{{\\'o}}jcik, Dariusz A.}},\n"
                f"  title   = {{{APP_NAME}}},\n  year    = {{{year}}},\n{field}  url     = {{{APP_URL}}},\n"
                f"  note    = {{Source code: {SOURCE_URL}}}\n}}", language="bibtex", wrap_lines=True)
        st.caption("Please also cite [Miles et al. (2025)](https://doi.org/10.1007/s11214-025-01184-4) for the mission, the "
                   "papers of the instruments you use, listed under Mission Info, and follow the "
                   "[rules of use](https://tracers.physics.uiowa.edu/rules-use) of the TRACERS team.")
