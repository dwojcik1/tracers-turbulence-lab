# TRACERS Turbulence Lab

A web app for studying plasma turbulence and waves with data of NASA's TRACERS mission, two spacecraft that cross the polar cusps one behind the other in low Earth orbit. You choose an instrument and a pass; the app gets the data and computes an event overview, spectra and increment statistics. There is nothing to install.

Open it at https://tracers-turbulence-lab.streamlit.app. The [MMS Turbulence Lab](https://mms-turbulence-lab.streamlit.app) and the [THEMIS Turbulence Lab](https://themis-turbulence-lab.streamlit.app) use the same analysis methods.

## Data

A daily file of TRACERS holds 10 to 500 MB, so the app downloads only the chosen time range. It asks the [TRACERS portal](https://tracers-portal.physics.uiowa.edu) of the University of Iowa first, which was the fastest in our tests and has the most data. When the portal does not answer or has no data, the app asks the [SPDF archive](https://spdf.gsfc.nasa.gov/pub/data/tracers/) of NASA and then [CDAWeb](https://cdaweb.gsfc.nasa.gov).

| Instrument | Quantity | Public data |
| --- | --- | --- |
| MAG | DC magnetic field, and its perturbation with the IGRF field removed | 16 samples/s, TRACERS 2 |
| MSC | AC magnetic field | 2048 samples/s in the region of interest |
| EFI | AC electric field in the spin plane | 2048 samples/s in the region of interest |
| ACE | Electron energy spectra | every 50 ms in the region of interest |
| ACI | Ion energy spectra | every 0.3 s in the region of interest |
| MAGIC | DC magnetic field of a technology test | 16 samples/s, TRACERS 2 |
| ACE, level 3 | Electrons by energy and pitch angle | every 50 ms in the region of interest |
| WNA, level 3 | Spectra, polarization, wave normal angle and Poynting flux | 20 Hz to 1 kHz, TRACERS 2 |

Orbits come from [SSCWeb](https://sscweb.gsfc.nasa.gov) or the MSC files, the solar wind from 1-min OMNI, and the planned passes from the region of interest (ROI) lists of the University of Iowa. The form shows the passes of a day, how long each spacecraft really recorded in them, and the instruments with data. You can also plot the orbits or upload a CDF file of your own.

The data of the first example event, a cusp pass of TRACERS 2 on 22 December 2025, come with the app in `assets/example`, so it opens at once.

## Analysis

The event overview puts electrons, ions, the field perturbation and the power of magnetic and electric waves of one pass under each other, and the level 3 pitch angles, wave normal angle and ellipticity on request. Another page shows the place of both spacecraft in magnetic latitude and local time, the time between them, the solar wind upstream, and the measured field against IGRF-14 and the Tsyganenko T96 model. The plasma parameters are moments of the precipitating electrons and ions: density, temperature, energy flux and mean energy.

Power spectra use the Welch method. Their power-law ranges are found automatically, set by hand or searched by slope. There is also a Morlet wavelet spectrogram, and the variance anisotropy and compressibility of the magnetic field. The gyrofrequencies of O⁺, He⁺ and H⁺ follow from IGRF-14 at the spacecraft.

For intermittency there are PDFs with moments and their uncertainties, structure functions up to order 6 with scale-dependent kurtosis and extended self-similarity, the partial variance of increments (PVI) and the phase coherence index (Hada et al. 2003; Koga et al. 2007).

Figures can be sized for a journal column and saved as PNG or JPEG at 600 dpi, or as SVG or PDF. Data can be exported as CSV, text, CDF or netCDF. The address of a page holds the products and the interval, so a copied link reopens the same data.

## Good to know before you use the results

The app repeats these points, in a line, where the data are used.

- The MAG files are marked as preliminary by the instrument team. A tone at the spin period of 6 s remains in some intervals.
- MSC and EFI waveforms are divided by the response of the sensor given in the files, from 3 Hz and 8 Hz up. Lower frequencies are filtered out. The first and last 2 s of a pass (0.75 s for EFI) are cut, because the correction fails there. Between 3 and 7 Hz MSC gives 0.9 to 1.5 times the power of MAG in the four passes compared, and its spectra agree to 0.5 % with those of the level 3 wave analysis. Back-orbit snapshots that the MSC team flags as clipped are left out; for clipped packets inside a pass the app shows a note.
- MAGIC differs from MAG by hundreds of nT and has strong spin tones. Use it where MAG has no data, and not for weak fluctuations.
- The noise levels in the spectra were measured for this app in quiet data of TRACERS 2. They are not values of the instrument teams. No slopes are fitted to a spectrum at that level.
- No public product gives the density of the cold plasma around the spacecraft, or its flow velocity. The app therefore has no Alfvén speed, inertial lengths, energy cascade rate or names for the spectral ranges.
- A spectrum measured at 7.6 km/s mixes structures at rest with waves. Turning frequency into wavelength assumes the former.
- The power in the level 3 wave analysis is two-sided in the files. The app doubles it, so that it compares with the other spectra.
- The absolute ion flux of ACI is known to a factor of 2 or more, according to its team.

## Run it on your computer

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run streamlit run streamlit_app.py
```

Downloads are kept in `.cache`, up to 2 GB; set `TRACERS_DATA_DIR` to use another folder.

The app starts in `streamlit_app.py`. `mission.py` describes the mission: its instruments, servers and pages, and where their data come from. The pages, the figures, the physics, the export and the access to servers are in [sunearthlab](https://github.com/dwojcik1/sunearthlab), the package these mission apps share. What belongs to TRACERS alone is here: the instruments and the loader in `tracers_data.py`, the response of the wave sensors in `wave_sensors.py`, their quiet levels in `spectrum.py`, the request, the passes and the model field in `session/`, the forms in `ui/`, and the overview, location and particle pages in `views/`.

## Citation

If you use the app in your work, please cite it as given in `CITATION.cff` or under "How to Cite This App" on its first page. Please also cite [Miles et al. (2025)](https://doi.org/10.1007/s11214-025-01184-4) and the papers of the instruments you use, and follow the [rules of use](https://tracers.physics.uiowa.edu/rules-use) of the TRACERS team.

## Author and license

Dariusz A. Wójcik, https://dwojcik1.github.io

The code is open source under the [Apache License 2.0](LICENSE). The files of other projects in `static/pdf/` keep their own licenses.

## Acknowledgements

I thank Dr. David G. Sibeck and Dr. John C. Dorelli for sponsoring my research at NASA Goddard Space Flight Center (GSFC).

We thank the TRACERS mission team, led by the University of Iowa and supported by NASA's Heliophysics Explorers Program, for the data used in this study, which were obtained from CDAWeb, the SPDF archive and the TRACERS portal. The level 3 wave analysis was computed by the team with PRASSADCO (Santolík et al. 2003).
