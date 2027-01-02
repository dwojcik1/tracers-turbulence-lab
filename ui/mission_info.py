"""
The dialog about the TRACERS mission. Styles live in sunearthlab, diagrams in mission_svg.py.
"""

import streamlit as st

# Papers on the instruments in Space Science Reviews
_PAPERS = {'mag': ("Strangeway et al. 2025", "10.1007/s11214-025-01212-3"), 'msc': ("Hospodarsky et al. 2025", "10.1007/s11214-025-01200-7"),
           'efi': ("Bonnell et al. 2025", "10.1007/s11214-025-01202-5"), 'ace': ("Halekas et al. 2025", "10.1007/s11214-025-01147-9"),
           'aci': ("Fuselier et al. 2025", "10.1007/s11214-025-01154-w"), 'magic': ("Miles et al. 2025", "10.1007/s11214-025-01191-5")}


@st.dialog("TRACERS", width="large")
def view_mission_modal():
    from mission_svg import cusp_svg, tandem_svg

    st.markdown("""
    <p class="mission-lede">
        NASA's TRACERS mission (Tandem Reconnection and Cusp Electrodynamics Reconnaissance Satellites), led by the University
        of Iowa, asks whether <strong>reconnection at the dayside magnetopause changes mostly in space or in time</strong>. Two
        identical spacecraft, launched on 23 July 2025, follow each other through the polar cusps, where the field lines
        opened by reconnection reach the ionosphere.
    </p>
    """, unsafe_allow_html=True)

    figures = [
        ("2", "", "Identical spacecraft on one orbit"),
        ("590", "km", "Altitude, Sun-synchronous orbit"),
        ("10–120", "s", "Time between the two"),
        ("2048", "/s", "Waveforms of MSC and EFI"),
    ]
    cells = "".join(f'<div class="mission-figure"><div class="value">{value}'
                    + (f'<span class="unit">{unit}</span>' if unit else "")
                    + f'</div><div class="label">{label}</div></div>' for value, unit, label in figures)
    st.markdown(f'<div class="mission-figures">{cells}</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="mission-diagrams">
        <figure class="mission-section">
            <h3>The Cusps</h3>
            {cusp_svg()}
            <figcaption>Particles from the solar wind reach low altitude through the two cusps. Each orbit has a region of interest
            (ROI) of about 6 to 8 minutes there with high data rates. Outside of it, in the back orbit, the rates are low.
            Not to scale.</figcaption>
        </figure>
        <figure class="mission-section">
            <h3>In Tandem</h3>
            {tandem_svg()}
            <figcaption>A structure that both see at the same place is spatial; one that changed between the two visits is
            temporal. The battery of TRACERS 1 failed soon after launch, so it takes data in sunlight only.</figcaption>
        </figure>
    </div>
    """, unsafe_allow_html=True)

    link = lambda key: f'<a href="https://doi.org/{_PAPERS[key][1]}" target="_blank">{_PAPERS[key][0]}</a>'
    st.markdown(f"""
    <div class="mission-section">
        <h3>Instruments in This App</h3>
        <table class="mission-table">
            <thead><tr><th>Instrument</th><th>Measures</th><th>Public data</th><th>Paper</th></tr></thead>
            <tbody>
                <tr><td>MAG</td><td>DC magnetic field</td><td>16 /s, TRACERS 2 only</td><td>{link('mag')}</td></tr>
                <tr><td>MSC</td><td>AC magnetic field, waves</td><td>2048 /s in the ROI</td><td>{link('msc')}</td></tr>
                <tr><td>EFI</td><td>AC electric field in the spin plane</td><td>2048 /s in the ROI</td><td>{link('efi')}</td></tr>
                <tr><td>ACE</td><td>Electrons, 20 eV to 13.5 keV</td><td>50 ms in the ROI</td><td>{link('ace')}</td></tr>
                <tr><td>ACI</td><td>Ions, 8 eV to 20 keV</td><td>0.3 s in the ROI</td><td>{link('aci')}</td></tr>
                <tr><td>MAGIC</td><td>DC magnetic field, technology test</td><td>16 /s, TRACERS 2 only</td><td>{link('magic')}</td></tr>
                <tr><td>ACE level 3</td><td>Electrons by pitch angle, from ACE and MAG</td><td>50 ms in the ROI</td><td>{link('ace')}</td></tr>
                <tr><td>WNA level 3</td><td>Wave normal angle, polarization, Poynting flux</td><td>20 Hz to 1 kHz, TRACERS 2 only</td><td>{link('msc')}</td></tr>
            </tbody>
        </table>
    </div>
    """, unsafe_allow_html=True)

    # Each entry was checked against the abstract; links resolve via DOI.
    st.markdown("""
    <div class="mission-section">
        <h3>First Results</h3>
        <ul class="grid-2">
            <li><strong>Mostly spatial</strong> In the first tandem crossings, November 2025 to February 2026, the spatial changes of magnetopause
                reconnection dominate over the temporal ones by at least a factor of 2 (preliminary).
                <a href="https://doi.org/10.1029/2026JA035648" target="_blank">Fuselier et al. 2026, JGR</a></li>
            <li><strong>Where the ions enter</strong> The shape of ion dispersions in the cusp is linked to the place of reconnection at the
                magnetopause.
                <a href="https://doi.org/10.1029/2026JA035586" target="_blank">Trattner et al. 2026, JGR</a></li>
            <li><strong>Dual-lobe reconnection</strong> Reversed ion dispersions in the northern cusp while THEMIS D saw captured
                magnetosheath plasma at the magnetopause.
                <a href="https://doi.org/10.1029/2026GL123404" target="_blank">Øieroset et al. 2026, GRL</a></li>
            <li><strong>Cusp in a storm</strong> Stronger and more poleward precipitation during the storm of 30 September 2025.
                <a href="https://doi.org/10.1029/2026JA035696" target="_blank">Soni et al. 2026, JGR</a></li>
            <li><strong>Auroral arcs</strong> Fine energy and angular structure of electrons above nightside arcs, with THEMIS and MetOp.
                <a href="https://doi.org/10.1029/2026GL124931" target="_blank">Kamaletdinov et al. 2026, GRL</a></li>
            <li><strong>The mission</strong> Goals, spacecraft and instruments.
                <a href="https://doi.org/10.1007/s11214-025-01184-4" target="_blank">Miles et al. 2025, Space Sci. Rev.</a></li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    if st.button("Close", width="stretch"):
        st.rerun()
