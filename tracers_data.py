"""
tracers_data.py - TRACERS data as DataFrames

The instruments with their products, and a loader that turns what sources.py finds into DataFrames on a UTC index. Also
the passes of a day, positions, the solar wind and uploaded files.
"""

import hashlib
import io
import logging
import os
import pickle
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

import sources
from errors import DamagedFile, DataError, NoData, Unreachable
from sources import Archive

log = logging.getLogger(__name__)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.environ.get('TRACERS_DATA_DIR') or os.path.join(APP_DIR, '.cache')
EXAMPLE_DIR = os.path.join(APP_DIR, 'assets', 'example')     # one pass that comes with the app
CACHE_BYTES = 2_000_000_000      # downloads kept on disk; the oldest are deleted beyond it
MISSION_START = date(2025, 8, 4)        # first public data
R_E_KM = 6371.2

SSCWEB = "https://sscweb.gsfc.nasa.gov/WS/sscr/2/locations"
ROI_LIST = sources.IOWA + "/ancillary/TS{0}/events/roi_intervals/ts{0}_roi-list.csv"

SPACECRAFT = {'1': 'TRACERS 1', '2': 'TRACERS 2'}
LEVELS = {'L2': "Level 2, calibrated", 'L3': "Level 3, derived"}
COORDS = {
    'fac': 'FAC (field-aligned)', 'sm': 'SM (solar magnetic)', 'geo': 'GEO (geographic)', 'gei': 'GEI J2000 (inertial)',
    'nec': 'NEC (north, east, center)', 'tscs': 'TSCS (spinning spacecraft)',
}
WAVEFORM_HZ, PACKET = 2048.0, 1024          # MSC and EFI send packets of 0.5 s
PACKET_DELAY_NS = 77_000                    # from the time of a packet to its first sample, the same for both
CLIPPED = 32                                # bit of the MSC flag: signal at the limit of the sensor


@dataclass(frozen=True)
class Instrument:
    short: str
    name: str
    products: dict                   # code -> label
    coords: dict                     # product -> coordinate systems, the first is the default
    hz: float                        # samples per second, for the size check
    max_hours: float                 # longest interval of one product
    archive: Archive = None          # daily files at SPDF and Iowa
    dataset: str = ''                # CDAWeb dataset without the spacecraft, 'L2_MSC_BAC'
    craft: tuple = ('1', '2')
    duty: float = 1.0                # part of an orbit with data at the full rate
    level: str = 'L2'
    notice: str = ''                 # what to know before using it, one line


_DAY = 'L2/TS{p}/{d:%Y/%m/%d}'
_WAVES = {'roi': 'ROI waveform', 'all': 'ROI waveform and back-orbit snapshots'}
_FIELD = {'db': 'Perturbation δB, IGRF removed', 'b': 'Full field B'}
INSTRUMENTS = {
    'mag': Instrument(
        'MAG', 'Fluxgate magnetometer', _FIELD, {'db': ('fac', 'sm', 'geo', 'gei'), 'b': ('geo', 'gei')}, 16, 72,
        Archive('mag/l2/bdc-16sps', 'l2_mag_bdc-16sps', _DAY), 'L2_MAG_BDC-16SPS', ('2',),
        notice="preliminary calibration; a tone at the 6 s spin period remains in some intervals"),
    'msc': Instrument(
        'MSC', 'Search-coil magnetometer', _WAVES, {'roi': ('fac', 'tscs'), 'all': ('fac', 'tscs')}, WAVEFORM_HZ, 6,
        Archive('msc_searchcoil/l2/bac', 'l2_msc_bac', _DAY), 'L2_MSC_BAC', duty=0.12,
        notice="valid from 3 Hz up; 0.9 to 1.5 times the power of MAG between 3 and 7 Hz"),
    'efi': Instrument(
        'EFI', 'AC electric field', _WAVES, {'roi': ('tscs',), 'all': ('tscs',)}, WAVEFORM_HZ, 6,
        Archive('efi/l2/eac', 'l2_efi_eac', _DAY), 'L2_EFI_EAC', duty=0.12,
        notice="valid from 8 Hz up; two components in the spin plane that turn with the spacecraft"),
    'ace': Instrument(
        'ACE', 'Cusp electrons, energy spectra', {'flux': 'Energy flux, mean over directions'}, {'flux': ('',)}, 20, 4,
        Archive('ace_cusp-electrons/l2/def_diff-en-flux', 'l2_ace_def', _DAY), 'L2_ACE_DEF', duty=0.12,
        notice="below about 200 eV the spacecraft hides a part of the view in some months"),
    'aci': Instrument(
        'ACI', 'Cusp ions, energy spectra', {'flux': 'Energy flux, mean over directions'}, {'flux': ('',)}, 3.2, 24,
        Archive('aci_cusp-ions/l2/ipd_ion-dist', 'l2_aci_ipd', _DAY), 'L2_ACI_IPD', duty=0.12,
        notice="absolute flux uncertain by a factor of 2 or more; settings changed until 15 January 2026"),
    'magic': Instrument(
        'MAGIC', 'Technology demonstration magnetometer', _FIELD, {'db': ('fac', 'nec'), 'b': ('nec', 'gei')}, 16, 72,
        Archive('magic/l2/bdc-16sps', 'l2_magic_bdc-16sps', 'MAGIC/TS{p}/L2/{d:%Y/%m}'), 'L2_MAGIC_BDC-16SPS', ('2',),
        notice="strong spin tones, and hundreds of nT away from MAG: not for weak fluctuations or slopes"),
    'orbit': Instrument('ORBIT', 'Spacecraft position', {'pos': 'Position, 1 min'}, {'pos': ('geo', 'sm')}, 1 / 60, 168),
    'pad': Instrument(
        'ACE', 'Cusp electrons, pitch angles',
        {'ranges': 'Energy spectra in three ranges of pitch angle', 'angles': 'Pitch-angle distribution in two energy bands'},
        {'ranges': ('',), 'angles': ('',)}, 20, 2,
        Archive('ace_cusp-electrons/l3/def_pitch-angle-dist', 'l3_ace_pitch-angle-dist', 'L3/TS{p}/{d:%Y/%m/%d}'),
        'L3_ACE_PITCH-ANGLE-DIST', duty=0.12, level='L3',
        notice="below about 200 eV the spacecraft hides a part of the view in some months"),
    'wna': Instrument(
        'WNA', 'Wave analysis of MSC and EFI',
        {'power': 'Power of δB⊥, δB∥ and δE', 'polarization': 'Wave normal angle, ellipticity and planarity',
         'poynting': 'Poynting flux, size and direction'},
        {'power': ('',), 'polarization': ('',), 'poynting': ('',)}, 11, 6,
        Archive('msc-efi/l3/wave_normal_angle', r'l3_wna_\w+?'), craft=('2',), duty=0.12, level='L3',
        notice="preliminary files, version 0; directions mean little where the planarity is low"),
}


def craft(probe: str) -> str:
    """'2' -> 'TRACERS 2'."""
    return SPACECRAFT.get(str(probe or ''), '')


def product_label(inst: str, product: str) -> str:
    return INSTRUMENTS[inst].products.get(product, product)


def coordinates(inst: str, product: str, probes) -> tuple:
    """Coordinate systems with data for all of these spacecraft, the first is the default. The MSC files of TRACERS 1 hold no
    field-aligned data: its attitude is not public."""
    coords = INSTRUMENTS[inst].coords[product]
    return tuple(c for c in coords if c != 'fac') if inst == 'msc' and '1' in probes else coords


def spec_label(spec: dict) -> str:
    """'MAG perturbation δB' for a load-list entry."""
    inst, label = INSTRUMENTS[spec['inst']], product_label(spec['inst'], spec['product']).split(',')[0]
    return f"{inst.short}{' L3' if inst.level == 'L3' else ''} {label if label.startswith('ROI') else label[0].lower() + label[1:]}"


def expected_samples(spec: dict, seconds: float) -> float:
    """Samples at the full rate: all of a short interval, and its usual part of each orbit in a long one."""
    inst = INSTRUMENTS[spec['inst']]
    return inst.hz * min(seconds, 600 + inst.duty * seconds)


@contextmanager
def _reading(what: str, hint: str = ''):
    """Report a failure inside cdflib as a DataError, with the cause in the log. It has no error class of its own:
    a damaged file raises a KeyError, a UnicodeDecodeError, a zlib.error, ..."""
    try:
        yield
    except DataError:
        raise
    except Exception as e:
        log.exception("Cannot read %s", what)
        raise DamagedFile(f"{what} could not be read ({type(e).__name__})", hint) from e


# Cache on disk

def _cache_path(folder: str, name: str) -> str:
    path = os.path.join(CACHE_DIR, folder)
    os.makedirs(path, exist_ok=True)
    return os.path.join(path, name)


def _write(path: str, content: bytes):
    """Write a file in one step, so that another session never reads half of it."""
    part = f"{path}.{os.getpid()}.{time.time_ns()}.part"
    with open(part, 'wb') as f:
        f.write(content)
    os.replace(part, path)


def _trim_cache(folder: str):
    """Delete the files used longest ago beyond CACHE_BYTES."""
    root = os.path.join(CACHE_DIR, folder)
    files = []
    for name in os.listdir(root):
        try:
            info = os.stat(os.path.join(root, name))
        except OSError:          # deleted by another session
            continue
        files.append((info.st_mtime, info.st_size, os.path.join(root, name)))
    total = sum(size for _, size, _ in files)
    for _, size, path in sorted(files):
        if total <= CACHE_BYTES:
            break
        try:
            os.unlink(path)
        except OSError:
            continue
        total -= size


def _unpickled(path: str):
    """The content of a cache file, or None when it is damaged. It is deleted then, and the data are loaded again."""
    try:
        with open(path, 'rb') as f:
            return pickle.load(f)
    except Exception:      # a damaged pickle can raise any error, see the documentation of pickle
        log.warning("Damaged cache file deleted: %s", path, exc_info=True)
        os.unlink(path)
        return None


def _cached_days(folder: str, name: str, start, end, fetch, changes_for_days: int) -> list:
    """fetch(day) for every UTC day of [start, end], kept on disk. Days younger than changes_for_days are fetched again
    after 12 hours, since their data still change."""
    out = []
    day = pd.Timestamp(start).normalize()
    while day <= pd.Timestamp(end):
        path = _cache_path(folder, f"{name}_{day:%Y%m%d}.pkl")
        recent = (pd.Timestamp.now('UTC').tz_localize(None) - day).days < changes_for_days
        fresh = os.path.exists(path) and (not recent or time.time() - os.path.getmtime(path) < 12 * 3600)
        df = _unpickled(path) if fresh else None
        if df is None:
            df = fetch(day)
            if df is not None:
                _write(path, pickle.dumps(df))
        if df is not None:
            out.append(df)
        day += pd.Timedelta(days=1)
    return out


# Download

def _variables(inst: str, product: str, probe: str, coord: str) -> tuple:
    """(time axis, variables at CDAWeb, more variables of the daily files)."""
    pre, pre3 = f"ts{probe}_l2", f"ts{probe}_l3"
    frame = {'gei': 'gei2000'}.get(coord, coord)
    if inst == 'mag':
        return f"{pre}_mag_16sps_epoch", (f"{pre}_mag_16sps_{frame}_{'deltab' if product == 'db' else 'b'}",), ()
    if inst == 'magic':
        return 'Epoch', (f"{pre}_magic_{'gei2000' if coord == 'gei' else 'ts2_nec'}_bdc", f"{pre}_magic_b_flag_qual"), ()
    if inst == 'msc':
        return 'Epoch', (f"{pre}_bac_{coord}",), ('EpochOffset', 'flags')
    if inst == 'efi':
        return f"{pre}_eac_packet_start", (f"{pre}_eac_TSCS",), ()
    if inst in ('ace', 'aci'):
        return 'Epoch', (f"{pre}_{'ace_def' if inst == 'ace' else 'aci_tscs_def'}",), (f"{pre}_{inst}_energy",)
    if inst == 'pad':
        return 'Epoch', (f"{pre3}_ace_pitch_def",), (f"{pre3}_ace_energy", f"{pre3}_ace_pitch_angle")
    names = {'power': ('bsumperp', 'b3', 'esum1_2'), 'polarization': ('thsvd', 'ellsvd', 'plansvd', 'bsum'),
             'poynting': ('poyf1_2', 'thpoyf1_2', 'bsum')}[product]
    return 'Epoch', tuple(f"{pre3}_wna_{n}" for n in names), ('Frequency',)


def _data_path(inst: str, product: str, probe: str, coord: str, trange) -> str:
    """Where a download is kept: in the cache, or with the app for the first example event, which therefore opens at
    once and also without a network."""
    variables = _variables(inst, product, probe, coord)[1]
    key = hashlib.sha1("|".join((inst, probe, *variables, *map(str, trange))).encode()).hexdigest()[:16]
    name = f"ts{probe}_{inst}_{pd.Timestamp(trange[0]):%Y%m%dT%H%M%S}_{key}.npz"
    example = os.path.join(EXAMPLE_DIR, name)
    return example if os.path.exists(example) else _cache_path('data', name)


def on_disk(item: dict) -> bool:
    """Is this product on the server of the app already?"""
    return item['inst'] == 'orbit' or os.path.exists(_data_path(*(item[k] for k in ('inst', 'product', 'probe', 'coord', 'trange'))))


def _download(inst: str, product: str, probe: str, coord: str, t0: pd.Timestamp, t1: pd.Timestamp) -> dict:
    """The variables of a product from the first source that has them."""
    spec = INSTRUMENTS[inst]
    axis, variables, more = _variables(inst, product, probe, coord)
    whole = {'per_record': {variables[0]: PACKET}} if inst == 'efi' else {}
    if inst in ('msc', 'efi'):               # the ends are lost in the correction for the sensor, and a packet lasts 0.5 s
        from physics import edge_seconds
        margin = pd.Timedelta(seconds=edge_seconds(spec.short) + 0.5)
        t0, t1 = t0 - margin, t1 + margin
    archives = [(w, lambda w=w: sources.from_archive(w, spec.archive, probe, axis, variables + more, t0, t1, **whole))
                for w in ('iowa', 'spdf') if w == 'spdf' or spec.archive.iowa]
    service = [('cdaweb', lambda: sources.from_cdaweb(f"TS{probe}_{spec.dataset}", variables, t0, t1))] if spec.dataset else []
    where, data = sources.first_answer(archives + service)
    return data | {'source': np.array(where)}


def fetch(inst: str, product: str, probe: str, coord: str, trange) -> dict:
    """Variables of one product over an interval, from the disk when they are there."""
    path = _data_path(inst, product, probe, coord, trange)
    if os.path.exists(path):
        try:
            data = sources.unpacked(path)
            if not path.startswith(EXAMPLE_DIR):
                os.utime(path)           # the cache deletes the files used longest ago
            return data
        except Exception:      # a damaged file: numpy and zipfile raise many kinds of errors
            log.warning("Damaged cache file: %s", path, exc_info=True)
    try:
        data = _download(inst, product, probe, coord, pd.Timestamp(trange[0]), pd.Timestamp(trange[1]))
    except NoData as e:
        asked = "SPDF" if not INSTRUMENTS[inst].archive.iowa else "the TRACERS portal in Iowa or at SPDF"
        raise NoData(f"no {INSTRUMENTS[inst].short} data of {craft(probe)} in this interval at {asked}") from e
    _write(_cache_path('data', os.path.basename(path)), sources.packed(data))
    _trim_cache('data')
    return data


def prefetch(items: list):
    """Download several products side by side. Errors are left to the loader, which asks again and reports them."""
    from concurrent.futures import ThreadPoolExecutor

    def one(it):
        try:
            fetch(it['inst'], it['product'], it['probe'], it['coord'], it['trange'])
        except (DataError, OSError) as e:
            log.info("Not fetched ahead: %s", e)
    wanted = [it for it in items if it['inst'] != 'orbit' and it['probe'] in INSTRUMENTS[it['inst']].craft and not on_disk(it)]
    if len(wanted) > 1:
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(one, wanted))


# Conversion

def _epoch(tt2000) -> np.ndarray:
    """TT2000 times as int64 nanoseconds of UTC since 1970. There was no leap second since 2017."""
    from cdflib import cdfepoch
    t = np.atleast_1d(np.asarray(tt2000)).astype(np.int64)
    first = np.asarray(cdfepoch.to_datetime(t[:1])).astype('datetime64[ns]').astype(np.int64)[0]
    return first + (t - t[0])


def _values(array, dtype=np.float64) -> np.ndarray:
    v = np.array(array, dtype=dtype)
    v[np.abs(v) > 1e30] = np.nan
    return v


def _steady(t: np.ndarray, y: np.ndarray, dt: float):
    """Sorted times without repeats. Where the data rate changes, MAG has two samples almost at the same time."""
    order = np.argsort(t, kind='stable')
    t, y = t[order], y[order]
    keep = np.r_[True, np.diff(t) > 0.5e9 * dt]
    return t[keep], y[keep]


def _clip(t: np.ndarray, y: np.ndarray, trange, what: str) -> tuple:
    t0, t1 = pd.Timestamp(trange[0]), pd.Timestamp(trange[1])
    keep = (t >= t0.value) & (t <= t1.value)
    if not keep.any() or not np.isfinite(y[keep]).any():
        raise NoData(f"no {what} in this interval")
    return t[keep], y[keep]


def stretches(t: np.ndarray, dt: float) -> list:
    """[(first, last + 1)] of the parts of a time axis without a gap."""
    cut = np.nonzero(np.diff(t) > 1.5e9 * dt)[0] + 1
    return list(zip(np.r_[0, cut].tolist(), np.r_[cut, len(t)].tolist()))


def _index(t: np.ndarray) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(t.astype('datetime64[ns]'), name='time')


def _vector_frame(t: np.ndarray, y: np.ndarray, sym: str) -> pd.DataFrame:
    df = pd.DataFrame(y, index=_index(t), columns=[f"{sym}{c}" for c in 'xyz'[:y.shape[1]]])
    df[f"{sym}t"] = np.sqrt((y ** 2).sum(axis=1))
    return df


def _waveform(data: dict, axis: str, name: str, product: str, trange, short: str) -> tuple:
    """(times, values, clipped packets in them) of MSC or EFI, divided by the response of the sensor.

    Clipped packets of a pass stay: few samples in them are cut off, and they hold the strongest fluctuations, without
    which the power can be three times too low. A clipped back-orbit snapshot is left out, since nothing around it tells
    whether it is a signal."""
    from physics import edge_seconds, remove_response
    dt = 1 / WAVEFORM_HZ
    y, clipped = _values(data[name]), np.empty(0, dtype=np.int64)
    if axis in data:                 # one time for each packet
        t = _epoch(data[axis])
        y = y.reshape(len(t), PACKET, -1)
        if 'flags' in data:
            clipped = t[(np.asarray(data['flags']).ravel().astype(int) & CLIPPED) > 0] + PACKET_DELAY_NS
        t = (t[:, None] + PACKET_DELAY_NS + (np.arange(PACKET) * 1e9 / WAVEFORM_HZ).astype(np.int64)).ravel()
        y = y.reshape(-1, y.shape[2])
    else:                            # CDAWeb gives EFI a time for each sample
        t = _epoch(data['Epoch'])
    t, y = _steady(t, y, dt)
    bad = ~np.isfinite(y).all(axis=1)
    if bad.all():
        raise NoData(f"{short} has no data in this frame here: the attitude of the spacecraft is not final yet",
                     "Choose the TSCS frame, which does not need it.")
    shortest = 2.0 if product == 'roi' else 0.4              # back-orbit snapshots last 0.5 s
    t, y = t[~bad], y[~bad]
    _clip(t, y, trange, f"{short} data")                     # is there any in the interval
    parts = [(a, b) for a, b in stretches(t, dt) if (b - a) * dt >= shortest]
    if not parts:
        raise NoData(f"{short} has only back-orbit snapshots of 0.5 s in this interval",
                     "Pick a pass from the list on the Load Data page, where the waveform has no gaps.")
    edge, times, values = int(edge_seconds(short) / dt), [], []
    for a, b in parts:
        snapshot = b - a <= 4 * edge
        if snapshot and ((clipped >= t[a]) & (clipped <= t[b - 1])).any():
            continue
        corrected = remove_response(y[a:b], dt, short)
        cut = 0 if snapshot else edge                        # a snapshot is too short to lose its ends
        times.append(t[a + cut:b - cut])
        values.append(corrected[cut:b - a - cut])
    if not times:
        raise NoData(f"every {short} snapshot of this interval is clipped at the limit of the sensor")
    t, y = _clip(np.concatenate(times), np.concatenate(values).astype(np.float32), trange, f"{short} data")
    inside = np.searchsorted(t, clipped + 1_000_000) > np.searchsorted(t, clipped - 1_000_000)
    return t, y, int(inside.sum())


def _spectrogram(t: np.ndarray, y: np.ndarray, channels: np.ndarray, label: str, unit: str, name: str = 'Energy',
                 channel_unit: str = 'eV', log_channels: bool = True, log_values: bool = True) -> pd.DataFrame:
    """Values against time and a channel: energy, frequency or pitch angle."""
    ok = np.isfinite(channels) & (channels > 0) & np.isfinite(y).any(axis=0)
    order = np.nonzero(ok)[0][np.argsort(channels[ok])]
    df = pd.DataFrame(y[:, order], index=_index(t), columns=[f"{c:.4g} {channel_unit}" for c in channels[order]])
    df.attrs.update(kind='spectrogram', label=label, unit=unit, channels=[float(c) for c in channels[order]], channel_name=name,
                    channel_unit=channel_unit, log_channels=log_channels, log_values=log_values)
    return df


_FLUX = ('Energy flux', 'eV/(cm² s sr eV)')


def _mean(y: np.ndarray, axis: int, weights: np.ndarray = None) -> np.ndarray:
    """Mean over the directions that have data."""
    w = np.ones(y.shape[axis]) if weights is None else weights
    w = w.reshape([-1 if k == axis else 1 for k in range(y.ndim)])
    good = np.isfinite(y)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(good, y * w, 0).sum(axis=axis) / np.where(good, w, 0).sum(axis=axis)


def _spectra(data: dict, flux: str, energy: str, trange, short: str) -> pd.DataFrame:
    """Energy spectra, averaged over the look directions."""
    t, y = _epoch(data['Epoch']), _mean(_values(data[flux], np.float32), 2)
    t, y = _clip(*_steady(t, y, 0.001), trange, f"{short} spectra")
    return _spectrogram(t, y, _values(data[energy]).ravel()[:y.shape[1]], *_FLUX)


PITCH_RANGES = {'0–30°': (0, 30), '75–105°': (75, 105), '150–180°': (150, 180)}
ENERGY_BANDS = {'0.1–1 keV': (100, 1000), '1–10 keV': (1000, 10_000)}


def _pitch_angles(data: dict, probe: str, product: str, trange) -> dict:
    """Electron energy spectra in ranges of pitch angle, or pitch-angle distributions in bands of energy."""
    pre = f"ts{probe}_l3_ace"
    t, y = _clip(*_steady(_epoch(data['Epoch']), _values(data[f"{pre}_pitch_def"], np.float32), 0.001), trange, "ACE pitch angles")
    energy, angle = (_values(data[f"{pre}_{k}"]).ravel() for k in ('energy', 'pitch_angle'))
    if product == 'ranges':
        solid = np.sin(np.radians(angle))
        return {f"Electrons {name}": _spectrogram(t, _mean(y[:, :, sel], 2, solid[sel]), energy, *_FLUX)
                for name, (a, b) in PITCH_RANGES.items() if (sel := (angle >= a) & (angle <= b)).any()}
    return {f"Pitch Angles {name}": _spectrogram(t, _mean(y[:, (energy >= a) & (energy < b)], 1), angle, *_FLUX, 'Pitch angle', '°', False)
            for name, (a, b) in ENERGY_BANDS.items()}


_WNA = {         # variable -> dataset name, label, unit, logarithmic color scale
    'bsumperp': ('δB⊥ Power', 'PSD', 'nT²/Hz', True), 'b3': ('δB∥ Power', 'PSD', 'nT²/Hz', True),
    'esum1_2': ('δE Power', 'PSD', '(mV/m)²/Hz', True), 'thsvd': ('Wave Normal Angle', 'Angle to B', '°', False),
    'ellsvd': ('Ellipticity', 'Ellipticity', '', False), 'plansvd': ('Planarity', 'Planarity', '', False),
    'poyf1_2': ('Poynting Flux', 'Poynting flux', 'nW/(m² Hz)', True), 'thpoyf1_2': ('Poynting Angle', 'Angle to B', '°', False)}


def _wave_analysis(data: dict, probe: str, trange) -> dict:
    """Spectrograms of the level 3 wave analysis. Its power is for positive and negative frequencies; twice that is the
    one-sided power used everywhere else in the app (the two then agree to 0.5 % with the spectra of MSC and EFI). Angles and polarization are left out where the magnetic power is not
    above the quiet level of MSC: they are random there."""
    from physics import noise_spectrum
    pre, t, freqs, out = f"ts{probe}_l3_wna_", _epoch(data['Epoch']), _values(data['Frequency']).ravel(), {}
    weak = 2 * _values(data[f"{pre}bsum"]) < 3 * noise_spectrum('MSC', freqs, 3) if f"{pre}bsum" in data else None
    for key, (name, label, unit, log_values) in _WNA.items():
        if pre + key not in data:
            continue
        y = _values(data[pre + key])
        if weak is not None:
            y[weak] = np.nan
        ts, ys = _clip(*_steady(t, y, 0.001), trange, "wave analysis")
        out[name] = _spectrogram(ts, ys * (2 if log_values else 1), freqs, label, unit, 'Frequency', 'Hz', True, log_values)
    return out


def _magic(data: dict, names: tuple, product: str, coord: str, probe: str, trange) -> tuple:
    """MAGIC without the samples its team flags: magnetic torquers on, or no final attitude."""
    from physics import igrf_nec, nec_to_fac
    t, y, flag = _epoch(data['Epoch']), _values(data[names[0]]), np.asarray(data[names[1]]).ravel()
    y[flag != 0] = np.nan
    if not np.isfinite(y).any():
        raise NoData("every MAGIC sample of this interval is flagged: magnetic torquers on or no final attitude")
    t, y = _clip(*_steady(t, y, 1 / 16), trange, "MAGIC data")
    if product == 'db':
        # The model field changes smoothly: once a second is enough
        grid = np.arange(t[0], t[-1] + 2_000_000_000, 1_000_000_000)
        model = igrf_nec(grid.astype('datetime64[ns]'), position_at(probe, grid))
        field = np.column_stack([np.interp(t - t[0], grid - t[0], model[:, i]) for i in range(3)])
        y = y - field
        if coord == 'fac':
            y = nec_to_fac(y, field)
    return t, y


# Loader

def load(inst: str, product: str, probe: str, trange, coord: str) -> dict:
    """Load one product of one spacecraft over trange = ('YYYY-mm-dd HH:MM:SS', ...).

    Returns {name: DataFrame}; every frame carries attrs kind ('vector' or 'spectrogram'), label, unit, coord, inst,
    instrument, product, probe, level, source and, for the wave sensors, lowest_hz and clipped (packets at the limit of the sensor)."""
    from physics import RESPONSE
    spec = INSTRUMENTS[inst]
    if product not in spec.products:
        raise DataError(f"unknown {spec.short} product '{product}'")
    if probe not in spec.craft:
        raise NoData(f"{craft(probe)} has no public {spec.short} data", "Choose TRACERS 2.")
    if coord not in coordinates(inst, product, probe):
        coord = coordinates(inst, product, probe)[0]
    about = dict(inst=inst, instrument=spec.short, product=product, probe=probe, level=spec.level)
    if inst == 'orbit':
        out = {'Position': positions(probe, trange[0], trange[1], coord)}
        about['level'] = ''
    else:
        data = fetch(inst, product, probe, coord, trange)
        axis, names, _ = _variables(inst, product, probe, coord)
        about['source'] = str(data.get('source', 'cdaweb'))
        with _reading(f"the {spec.short} data"):
            if inst == 'pad':
                out = _pitch_angles(data, probe, product, trange)
            elif inst == 'wna':
                out = _wave_analysis(data, probe, trange)
            elif inst in ('ace', 'aci'):
                out = {'Electrons' if inst == 'ace' else 'Ions': _spectra(data, names[0], f"ts{probe}_l2_{inst}_energy", trange, spec.short)}
            else:
                if inst == 'mag':
                    t, y = _clip(*_steady(_epoch(data[axis]), _values(data[names[0]]), 1 / 16), trange, "MAG data")
                elif inst == 'magic':
                    t, y = _magic(data, names, product, coord, probe, trange)
                else:
                    t, y, about['clipped'] = _waveform(data, axis, names[0], product, trange, spec.short)
                    about['lowest_hz'] = RESPONSE[spec.short][1]
                df = _vector_frame(t, y * 1e3, 'E') if inst == 'efi' else _vector_frame(t, y, 'B')
                df.attrs.update(kind='vector', label='δE' if inst == 'efi' else 'B' if product == 'b' else 'δB',
                                unit='mV/m' if inst == 'efi' else 'nT')
                out = {spec.short: df}
    for df in out.values():
        df.attrs.update(about, **({'coord': coord.upper()} if df.attrs['kind'] == 'vector' else {}))
    return out


# What exists on a day

def day_inventory(day: str) -> dict:
    """{(instrument, spacecraft): is there a daily file at SPDF or Iowa}, for every instrument with files."""
    from concurrent.futures import ThreadPoolExecutor
    date_, wanted = pd.Timestamp(day), [(k, p) for k, inst in INSTRUMENTS.items() if inst.archive for p in inst.craft]
    failed = []

    def one(key):
        answers = []
        for where in ('iowa', 'spdf'):
            try:
                if sources.daily_file(where, INSTRUMENTS[key[0]].archive, key[1], date_):
                    return True
                answers.append(False)
            except Unreachable as e:
                failed.append(e)
        return False if answers else None
    with ThreadPoolExecutor(4) as pool:
        found = dict(zip(wanted, pool.map(one, wanted)))
    if all(v is None for v in found.values()):
        raise failed[0]
    return found


def wave_stretches(probe: str, day: str) -> list:
    """[(start, end)] of the intervals of a UTC day with waveforms, at least a minute each: when the spacecraft was really
    taking data at the full rate. Read from the packet times of EFI, else of MSC."""
    d0, errors = pd.Timestamp(day), []
    for inst in ('efi', 'msc'):
        axis = _variables(inst, 'roi', probe, 'tscs')[0]
        for where in ('iowa', 'spdf'):
            try:
                url = sources.daily_file(where, INSTRUMENTS[inst].archive, probe, d0)
                if url:
                    t = _epoch(np.sort(sources.remote(url).read(axis).ravel()))
                    return [(pd.Timestamp(int(t[a])), pd.Timestamp(int(t[b - 1]))) for a, b in stretches(t, 2.0) if t[b - 1] - t[a] > 60e9]
            except DataError as e:
                errors.append(e)
    if errors:
        raise errors[0]
    return []


def roi_list(probe: str) -> pd.DataFrame:
    """Planned regions of interest of a spacecraft: start, end, orbit. The list is fetched again after 12 hours."""
    path = _cache_path('roi', f"ts{probe}.csv")
    if not os.path.exists(path) or time.time() - os.path.getmtime(path) > 12 * 3600:
        try:
            _write(path, sources.get(ROI_LIST.format(probe)).content)
        except DataError as e:
            if not os.path.exists(path):
                raise Unreachable("the list of passes at the University of Iowa could not be reached",
                                  "You can still type the times of an interval. Try again in a few minutes.") from e
    with _reading("the list of passes"):
        with open(path, 'rb') as f:
            df = pd.read_csv(io.BytesIO(f.read()), comment='#')
        out = pd.DataFrame({'start': pd.to_datetime(df['Start_Epoch']), 'end': pd.to_datetime(df['End_Epoch']),
                            'orbit': df['Orbit_Num'].astype(int)})
    return out.sort_values('start').reset_index(drop=True)


# Positions

def _orbit_sscweb(probe: str, day: pd.Timestamp) -> pd.DataFrame:
    url = f"{SSCWEB}/tracers{probe}/{day:%Y%m%dT%H%M%SZ},{day + pd.Timedelta(days=1):%Y%m%dT%H%M%SZ}/geo/"
    plain = _without_types(sources.get(url, headers={'Accept': 'application/json'}).json())
    with _reading("the answer of SSCWeb"):
        data = plain['Result'].get('Data') or []
        if not data:
            raise NoData("SSCWeb has no orbit of this day")
        times = pd.DatetimeIndex(pd.to_datetime(data[0]['Time'], utc=True)).tz_localize(None)
        xyz = data[0]['Coordinates'][0]
        return pd.DataFrame({x: xyz[x.upper()] for x in 'xyz'}, index=times.as_unit('ns'), dtype=np.float64)


def _without_types(x):
    """SSCWeb writes every object as [name of its Java class, object]."""
    if isinstance(x, list):
        if len(x) == 2 and isinstance(x[0], str) and '.' in x[0] and x[0][:1].islower():
            return _without_types(x[1])
        return [_without_types(v) for v in x]
    return {k: _without_types(v) for k, v in x.items()} if isinstance(x, dict) else x


def _orbit_from_msc(where: str, probe: str, day: pd.Timestamp) -> pd.DataFrame:
    """The positions written with the MSC packets: radius, colatitude and longitude. Minutes farther than 3 minutes from
    a packet are left out."""
    from scipy.interpolate import CubicSpline
    url = sources.daily_file(where, INSTRUMENTS['msc'].archive, probe, day)
    if not url:
        raise NoData("no MSC file of this day to take the orbit from")
    with _reading("the orbit in the MSC file"):
        cdf = sources.remote(url)
        t, (r, colat, lon) = _epoch(cdf.read('Epoch').ravel()), _values(cdf.read(f"ts{probe}_location")).T
        ok = np.isfinite(r) & np.r_[True, np.diff(t) > 20e9]          # one packet in 20 s is enough
        t, r, colat, lon = t[ok], r[ok], np.radians(colat[ok]), np.radians(lon[ok])
        xyz = np.column_stack([r * np.sin(colat) * np.cos(lon), r * np.sin(colat) * np.sin(lon), r * np.cos(colat)])
        grid = pd.date_range(day, day + pd.Timedelta(days=1), freq='min', inclusive='left').as_unit('ns')
        g = grid.values.astype(np.int64)
        after = np.clip(np.searchsorted(t, g), 1, len(t) - 1)
        near = (g >= t[0]) & (g <= t[-1]) & (t[after] - t[after - 1] < 180e9)
        return pd.DataFrame(CubicSpline((t - t[0]) / 1e9, xyz)((g - t[0]) / 1e9)[near], index=grid[near], columns=list('xyz'))


def _positions_day(probe: str, day: pd.Timestamp) -> pd.DataFrame:
    """Geographic positions of one UTC day in km, one a minute."""
    try:
        df = sources.first_answer([('sscweb', lambda: _orbit_sscweb(probe, day))]
                                  + [(w, lambda w=w: _orbit_from_msc(w, probe, day)) for w in ('iowa', 'spdf')])[1]
    except NoData:
        return None
    return df[df.index < day + pd.Timedelta(days=1)]


def orbit(probe: str, start, end) -> pd.DataFrame:
    """Geographic positions x, y, z in km with a margin of five minutes on both sides."""
    a, b = pd.Timestamp(start) - pd.Timedelta(minutes=5), pd.Timestamp(end) + pd.Timedelta(minutes=5)
    days = _cached_days('orbit', f"geo_ts{probe}", a, b, lambda d: _positions_day(probe, d), 30)
    df = pd.concat(days).sort_index() if days else pd.DataFrame(columns=list('xyz'), index=pd.DatetimeIndex([]))
    df = df[~df.index.duplicated()].loc[a:b]
    if len(df) < 4:
        raise NoData(f"there is no orbit of {craft(probe)} for this interval", "Choose another time.")
    return df


def position_at(probe: str, t_ns: np.ndarray) -> np.ndarray:
    """Geographic positions in km at any times, from a cubic spline through the minutes."""
    from scipy.interpolate import CubicSpline
    df = orbit(probe, pd.Timestamp(int(t_ns[0])), pd.Timestamp(int(t_ns[-1])))
    zero = df.index[0].value
    spline = CubicSpline((df.index.values.astype('datetime64[ns]').astype(np.int64) - zero) / 1e9, df.to_numpy())
    return spline((np.asarray(t_ns) - zero) / 1e9)


def positions(probe: str, start, end, coord: str) -> pd.DataFrame:
    """Position in R_E as a dataset of the app, one sample a minute and at least the two ends of the interval."""
    from physics import geo_to
    df = orbit(probe, start, end)
    inside = df.loc[pd.Timestamp(start).ceil('min'):pd.Timestamp(end).floor('min')]
    df = inside if len(inside) > 1 else df
    xyz = df.to_numpy() if coord == 'geo' else geo_to(coord, df.index.values, df.to_numpy())
    out = pd.DataFrame(xyz / R_E_KM, index=pd.DatetimeIndex(df.index, name='time'), columns=['X', 'Y', 'Z'])
    out['R'] = np.sqrt((out.to_numpy() ** 2).sum(axis=1))
    out.attrs.update(kind='vector', label='R', unit='R_E')
    return out


def magnetic_place(df: pd.DataFrame) -> pd.DataFrame:
    """Magnetic latitude (°), magnetic local time (h) and altitude (km) of an orbit from orbit()."""
    from physics import geo_to
    x, y, z = geo_to('sm', df.index.values, df.to_numpy()).T
    r = np.sqrt(x * x + y * y + z * z)
    return pd.DataFrame({'mlat': np.degrees(np.arcsin(z / r)), 'mlt': (12 + np.degrees(np.arctan2(y, x)) / 15) % 24,
                         'alt': r - R_E_KM}, index=df.index)


# OMNI solar wind, for the page on the location

# 1-min OMNI, time-shifted to the bow shock nose (King and Papitashvili 2005)
OMNI_VARS = {
    'F': 'B', 'BX_GSE': 'Bx', 'BY_GSM': 'By_GSM', 'BZ_GSM': 'Bz_GSM', 'flow_speed': 'V', 'proton_density': 'n',
    'Pressure': 'Pdyn', 'Mach_num': 'M_A', 'SYM_H': 'SYM_H', 'AE_INDEX': 'AE',
}
_OMNI_FILL = {'n': 999, 'Pdyn': 99, 'M_A': 999}


def _omni_from_spdf(day: pd.Timestamp) -> dict:
    """A day of the monthly OMNI file."""
    folder = f"{sources.SPDF}/omni/omni_cdaweb/hro_1min/{day:%Y}/"
    names = [n for n in sources.listing(folder) if n.startswith(f"omni_hro_1min_{day:%Y%m}01_v")]
    if not names:
        raise NoData("SPDF has no OMNI file of this month")
    zero = 62_167_219_200_000.0 + day.value / 1e6            # CDF_EPOCH counts milliseconds from the year 0
    return sources.cut(sources.remote(folder + names[-1]), 'Epoch', tuple(OMNI_VARS), zero, zero + 86_399_999)


def _omni_day(day: pd.Timestamp):
    """One UTC day of 1-min OMNI, fill values as NaN; None if not published."""
    import cdflib
    try:
        data = sources.first_answer([('spdf', lambda: _omni_from_spdf(day)), (
            'cdaweb', lambda: sources.from_cdaweb('OMNI_HRO_1MIN', tuple(OMNI_VARS), day, day + pd.Timedelta(days=1)))])[1]
    except NoData:
        return None
    if not data:
        return None
    cols = {}
    for var, name in OMNI_VARS.items():
        v = _values(data[var])
        v[np.abs(v) >= _OMNI_FILL.get(name, 9999)] = np.nan           # fill values are runs of 9s
        cols[name] = v
    return pd.DataFrame(cols, index=pd.DatetimeIndex(cdflib.cdfepoch.to_datetime(data['Epoch']), name='time'))


def load_omni(start, end) -> pd.DataFrame:
    """1-min OMNI for [start, end]. OMNI fills in late, so the last 60 days are fetched again after 12 hours."""
    frames = _cached_days('omni', 'omni_1min', start, end, _omni_day, 60)
    if not frames:
        return pd.DataFrame({c: pd.Series(dtype='float64') for c in OMNI_VARS.values()},
                            index=pd.DatetimeIndex([], name='time'))
    df = pd.concat(frames).sort_index()
    return df[~df.index.duplicated()].loc[pd.Timestamp(start):pd.Timestamp(end)]


# Uploaded CDF files

def _cdf_times(cdf, tvar: str, names: list):
    """A time axis as a DatetimeIndex, or None when the file has no usable one."""
    import cdflib
    if tvar not in names:
        return None
    vals = np.asarray(cdf.varget(tvar))
    if vals.size == 0:
        return None
    if cdf.varinq(tvar).Data_Type_Description in ('CDF_EPOCH', 'CDF_EPOCH16', 'CDF_TIME_TT2000'):
        return pd.DatetimeIndex(cdflib.cdfepoch.to_datetime(vals), name='time')
    return pd.DatetimeIndex(pd.to_datetime(vals.astype(np.float64), unit='s'), name='time')


def read_cdf(raw: bytes) -> dict:
    """Time series of a CDF file as {variable: DataFrame}: every variable with one value
    or a vector of 2 to 4 components per time, on its own time axis (DEPEND_0)."""
    import tempfile
    import cdflib
    with tempfile.NamedTemporaryFile(suffix='.cdf', delete=False) as tmp:
        tmp.write(raw)
        path = tmp.name
    try:
        with _reading("the uploaded file", "Download the file again from where you got it, "
                                            "and check that it opens in another program, such as Autoplot."):
            cdf = cdflib.CDF(path)
            info = cdf.cdf_info()
            names = list(info.zVariables) + list(info.rVariables)
            groups = {}
            for v in names:
                d = cdf.varattsget(v).get('DEPEND_0')
                if isinstance(d, str) and d in names and d != v:
                    groups.setdefault(d, []).append(v)
        if not groups:
            raise NoData("no variable in the file names its time axis (DEPEND_0)", "Choose a CDF file that follows the ISTP "
                         "conventions, as those of CDAWeb do.")
        out = {}
        for tvar, members in groups.items():
            with _reading(f"the time axis {tvar}"):
                times = _cdf_times(cdf, tvar, names)
            if times is None or len(times) < 3:
                continue
            for v in members:
                try:
                    with _reading(f"{v} of the uploaded file"):
                        arr = np.asarray(cdf.varget(v))
                except DataError:       # a variable without records or a damaged one: the others can still be used
                    continue
                if arr.dtype.kind not in 'fiu' or arr.ndim not in (1, 2) or len(arr) != len(times):
                    continue
                arr = arr.astype(np.float64)
                atts = cdf.varattsget(v)
                fill = atts.get('FILLVAL')
                if fill is not None:
                    arr[np.isclose(arr, float(np.asarray(fill).ravel()[0]))] = np.nan
                arr[np.abs(arr) > 1e30] = np.nan
                unit, coord = str(atts.get('UNITS', '') or '').strip(), ''
                if m := re.fullmatch(rf"(.*\S)\s+({'|'.join(COORDS).upper()})", unit):        # as this app exports them
                    unit, coord = m.groups()
                unit = unit.replace('^-3', '⁻³').replace('^3', '³')
                if arr.ndim == 1:
                    df = pd.DataFrame({v: arr}, index=times)
                    df.attrs.update(kind='scalar', label=v, unit=unit)
                elif arr.shape[1] in (2, 3, 4):
                    df = pd.DataFrame(arr, columns=['X', 'Y', 'Z', 'T'][:arr.shape[1]], index=times)
                    if 'T' not in df:
                        df['T'] = np.sqrt((arr ** 2).sum(axis=1))
                    df.attrs.update(kind='vector', label=v, unit=unit)
                else:
                    continue
                df = df[~df.index.duplicated()].sort_index()
                if np.isfinite(df.to_numpy()).any():
                    df.attrs.update(inst='', instrument='CDF', product='', probe='', level='', coord=coord if arr.ndim == 2 else '')
                    out[v] = df
        if not out:
            raise NoData("the file has no time series with one value or a vector of 2 to 4 components per time",
                         "Choose another CDF file, or load the data with the form.")
        return out
    finally:
        os.unlink(path)
