# TRACERS Turbulence Lab

A web app for studying plasma turbulence and waves with data of NASA's TRACERS mission, two spacecraft that cross the polar cusps one behind the other in low Earth orbit. You choose an instrument and a pass; the app gets the data and computes an event overview, spectra and increment statistics. There is nothing to install.

Open it at https://tracers-turbulence-lab.streamlit.app. The [MMS Turbulence Lab](https://mms-turbulence-lab.streamlit.app) and the [THEMIS Turbulence Lab](https://themis-turbulence-lab.streamlit.app) use the same analysis methods.

## Data

The app reads level 2 data from [CDAWeb](https://cdaweb.gsfc.nasa.gov). A daily file holds 20 to 460 MB, so CDAWeb cuts out the chosen time range and only that is downloaded.

| Instrument | Quantity | Public data |
| --- | --- | --- |
| MAG | DC magnetic field, and its perturbation with the IGRF field removed | 16 samples/s, TRACERS 2 |
| MSC | AC magnetic field | 2048 samples/s in the region of interest |
| EFI | AC electric field in the spin plane | 2048 samples/s in the region of interest |
| ACE | Electron energy spectra | every 50 ms in the region of interest |
| ACI | Ion energy spectra | every 0.3 s in the region of interest |
| MAGIC | DC magnetic field of a technology test | 16 samples/s, TRACERS 2 |

Orbits come from [SSCWeb](https://sscweb.gsfc.nasa.gov), the solar wind from 1-min OMNI, and the times of the passes from the region of interest (ROI) lists of the University of Iowa. The form shows the passes of a day and the instruments with data on it. You can also plot the orbits or upload a CDF file of your own.

The files of the first example event, a cusp pass of TRACERS 2 on 22 December 2025, come with the app in `assets/example`, so it opens at once and also while CDAWeb is down.

## Analysis

The event overview puts electrons, ions, the field perturbation and the power of magnetic and electric waves of one pass under each other. Another page shows the place of both spacecraft in magnetic latitude and local time, the time between them, and the solar wind upstream.

Power spectra use the Welch method. Their power-law ranges are found automatically, set by hand or searched by slope. There is also a Morlet wavelet spectrogram, and the variance anisotropy and compressibility of the magnetic field. The gyrofrequencies of O⁺, He⁺ and H⁺ follow from IGRF-14 at the spacecraft.

For intermittency there are PDFs with moments and their uncertainties, structure functions up to order 6 with scale-dependent kurtosis and extended self-similarity, the partial variance of increments (PVI) and the phase coherence index (Hada et al. 2003; Koga et al. 2007).

Figures can be sized for a journal column and saved as PNG or JPEG at 600 dpi, or as SVG or PDF. Data can be exported as CSV, text, CDF or netCDF. The address of a page holds the products and the interval, so a copied link reopens the same data.

## Good to know before you use the results

- The MAG files are marked as preliminary by the instrument team. A tone at the spin period of 6 s remains in some intervals.
- MSC and EFI waveforms are divided by the response of the sensor given in the files, from 3 Hz and 8 Hz up. Lower frequencies are filtered out. Between 3 and 7 Hz MSC gives 1.0 to 1.5 times the power of MAG in the three active passes compared.
- MAGIC differs from MAG by hundreds of nT and has strong spin tones. Use it where MAG has no data, and not for weak fluctuations.
- The noise levels in the spectra were measured for this app in quiet data of TRACERS 2. They are not values of the instrument teams.
- There are no public plasma moments yet, so the app has no plasma parameters, no energy cascade rate and no names for the spectral ranges.
- A spectrum measured at 7.6 km/s mixes structures at rest with waves. Turning frequency into wavelength assumes the former.
- The absolute ion flux of ACI is known to a factor of 2 or more, according to its team.

## Run it on your computer

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run streamlit run streamlit_app.py
```

Downloads are kept in `.cache`, up to 2 GB; set `TRACERS_DATA_DIR` to use another folder.

The app starts in `streamlit_app.py`. `views/` has one file per page, `ui/` the controls and forms the pages share, and `session/` the loaded data. The analysis is in `physics.py`, the figures in `plots.py` and `figure_settings.py`, and the data access, with the list of instruments, in `tracers_data.py`.

## Citation

If you use the app in your work, please cite it as given in `CITATION.cff` or under "How to Cite This App" on its first page. Please also cite [Miles et al. (2025)](https://doi.org/10.1007/s11214-025-01184-4) and the papers of the instruments you use, and follow the [rules of use](https://tracers.physics.uiowa.edu/rules-use) of the TRACERS team.

## Author and license

Dariusz A. Wójcik, https://dwojcik1.github.io

The code is open source under the [Apache License 2.0](LICENSE). The files of other projects in `static/pdf/` keep their own licenses.

## Acknowledgements

I thank Dr. David G. Sibeck and Dr. John C. Dorelli for sponsoring my research at NASA Goddard Space Flight Center (GSFC).

We thank the TRACERS mission team, led by the University of Iowa and supported by NASA's Heliophysics Explorers Program, for the data used in this study, which were obtained from the SPDF archive.
