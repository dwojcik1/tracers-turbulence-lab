"""
tracers_data.py - TRACERS data from CDAWeb

The products the pages use, and a loader that turns them into DataFrames on a UTC index. A day of TRACERS data is 20 to
460 MB per instrument, so the app never downloads daily files: the web service of CDAWeb cuts the variables and the
time range out of them and sends only that. Positions come from SSCWeb and the planned regions of interest (ROI), the
passes through the cusp with high data rates, from the TRACERS portal of the University of Iowa.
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

from errors import DamagedFile, DataError, NoData, Unreachable, explained

log = logging.getLogger(__name__)

CACHE_DIR = os.environ.get('TRACERS_DATA_DIR') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '.cache')
EXAMPLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets', 'example')     # CDAWeb files of one pass
CACHE_BYTES = 2_000_000_000      # downloads kept on disk; the oldest are deleted beyond it
MISSION_START = date(2025, 8, 4)        # first public data
R_E_KM = 6371.2

CDAWEB_REST = "https://cdaweb.gsfc.nasa.gov/WS/cdasr/1/dataviews/sp_phys/datasets"
SSCWEB_REST = "https://sscweb.gsfc.nasa.gov/WS/sscr/2/locations"
ROI_LIST = "https://tracers-portal.physics.uiowa.edu/ancillary/TS{0}/events/roi_intervals/ts{0}_roi-list.csv"

SPACECRAFT = {'1': 'TRACERS 1', '2': 'TRACERS 2'}
COORDS = {
    'fac': 'FAC (field-aligned)', 'sm': 'SM (solar magnetic)', 'geo': 'GEO (geographic)', 'gei': 'GEI J2000 (inertial)',
    'nec': 'NEC (north, east, center)', 'tscs': 'TSCS (spinning spacecraft)',
}
WAVEFORM_HZ = 2048.0


@dataclass(frozen=True)
class Instrument:
    short: str
    name: str
    products: dict                   # code -> label
    coords: dict                     # product -> coordinate systems, the first is the default
    hz: float                        # samples per second, for the size check
    max_hours: float                 # longest interval of one product
    dataset: str = ''                # CDAWeb dataset without the spacecraft, 'L2_MSC_BAC'
    craft: tuple = ('1', '2')
    duty: float = 1.0                # part of an orbit with data at the full rate


_WAVES = {'roi': 'ROI waveform', 'all': 'ROI waveform and back-orbit snapshots'}
INSTRUMENTS = {
    'mag': Instrument('MAG', 'Fluxgate magnetometer', {'db': 'Perturbation δB, IGRF removed', 'b': 'Full field B'},
                      {'db': ('fac', 'sm', 'geo', 'gei'), 'b': ('geo', 'gei')}, 16, 72, 'L2_MAG_BDC-16SPS', ('2',)),
    'msc': Instrument('MSC', 'Search-coil magnetometer', _WAVES, {'roi': ('fac', 'tscs'), 'all': ('fac', 'tscs')},
                      WAVEFORM_HZ, 6, 'L2_MSC_BAC', duty=0.12),
    'efi': Instrument('EFI', 'AC electric field', _WAVES, {'roi': ('tscs',), 'all': ('tscs',)}, WAVEFORM_HZ, 6,
                      'L2_EFI_EAC', duty=0.12),
    'ace': Instrument('ACE', 'Cusp electrons, energy spectra', {'flux': 'Energy flux, mean over directions'},
                      {'flux': ('',)}, 20, 4, 'L2_ACE_DEF', duty=0.12),
    'aci': Instrument('ACI', 'Cusp ions, energy spectra', {'flux': 'Energy flux, mean over directions'},
                      {'flux': ('',)}, 3.2, 24, 'L2_ACI_IPD', duty=0.12),
    'magic': Instrument('MAGIC', 'Technology demonstration magnetometer',
                        {'db': 'Perturbation δB, IGRF removed', 'b': 'Full field B'},
                        {'db': ('fac', 'nec'), 'b': ('nec', 'gei')}, 16, 72, 'L2_MAGIC_BDC-16SPS', ('2',)),
    'orbit': Instrument('ORBIT', 'Spacecraft position', {'pos': 'Position, 1 min'}, {'pos': ('geo', 'sm')}, 1 / 60, 168),
}


def craft(probe: str) -> str:
    """'2' -> 'TRACERS 2'."""
    return SPACECRAFT.get(str(probe or ''), '')


def product_label(inst: str, product: str) -> str:
    return INSTRUMENTS[inst].products.get(product, product)


def coordinates(inst: str, product: str, probes) -> tuple:
    """Coordinate systems with data for all of these spacecraft, the first is the default. The MSC files of TRACERS 1 hold no
    field-aligned data: its attitude is not public (every file checked up to September 2026)."""
    coords = INSTRUMENTS[inst].coords[product]
    return tuple(c for c in coords if c != 'fac') if inst == 'msc' and '1' in probes else coords


def spec_label(spec: dict) -> str:
    """'MAG perturbation δB' for a load-list entry."""
    label = product_label(spec['inst'], spec['product']).split(',')[0]
    return f"{INSTRUMENTS[spec['inst']].short} {label if label.startswith('ROI') else label[0].lower() + label[1:]}"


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


# CDAWeb

def dataset_id(inst: str, probe: str) -> str:
    return f"TS{probe}_{INSTRUMENTS[inst].dataset}"


def _variables(inst: str, product: str, probe: str, coord: str) -> tuple:
    """Variables to ask CDAWeb for; the first one holds the data."""
    pre = f"ts{probe}_l2"
    frame = {'gei': 'gei2000'}.get(coord, coord)
    return {'mag': lambda: (f"{pre}_mag_16sps_{frame}_{'deltab' if product == 'db' else 'b'}",),
            'magic': lambda: (f"{pre}_magic_{'gei2000' if coord == 'gei' else 'ts2_nec'}_bdc", f"{pre}_magic_b_flag_qual"),
            'msc': lambda: (f"{pre}_bac_{coord}",), 'efi': lambda: (f"{pre}_eac_TSCS",),
            'ace': lambda: (f"{pre}_ace_def",), 'aci': lambda: (f"{pre}_aci_tscs_def",)}[inst]()


def _request_path(dataset: str, variables: tuple, t0: pd.Timestamp, t1: pd.Timestamp) -> str:
    """Where the answer to a request is kept: in the cache, or with the app for the first example event, which therefore
    opens at once and also while CDAWeb is down."""
    key = hashlib.sha1("|".join((dataset, *variables, str(t0), str(t1))).encode()).hexdigest()[:16]
    name = f"{dataset}_{t0:%Y%m%dT%H%M%S}_{key}.cdf"
    example = os.path.join(EXAMPLE_DIR, name)
    return example if os.path.exists(example) else _cache_path('cdaweb', name)


def on_disk(item: dict) -> bool:
    """Is this product on the server of the app already?"""
    if item['inst'] == 'orbit':
        return True                  # a second or two
    t0, t1 = (pd.Timestamp(t) for t in item['trange'])
    variables = _variables(item['inst'], item['product'], item['probe'], item['coord'])
    return os.path.exists(_request_path(dataset_id(item['inst'], item['probe']), variables, t0, t1))


_down_until = 0.0          # after a failed connection CDAWeb is not asked again before this time


def _get(url: str, timeout: tuple, again: bool = False, **kwargs):
    """A GET from CDAWeb. When it cannot be reached, requests in the next half minute fail at once, so that a list of
    products does not wait for one timeout after another."""
    import requests
    global _down_until
    if time.monotonic() < _down_until and not again:
        raise Unreachable("CDAWeb could not be reached")
    try:
        return requests.get(url, timeout=timeout, **kwargs)
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
        _down_until = time.monotonic() + 30
        raise Unreachable("CDAWeb could not be reached") from e


def _ask_cdaweb(dataset: str, variables: tuple, t0: pd.Timestamp, t1: pd.Timestamp) -> bytes:
    """The CDF file CDAWeb makes of these variables and times. Raises NoData when there is nothing."""
    import requests
    a, b = (t.strftime('%Y%m%dT%H%M%SZ') for t in (t0.floor('s'), t1.ceil('s')))
    url = f"{CDAWEB_REST}/{dataset}/data/{a},{b}/{','.join(variables)}"
    for attempt in range(2):
        try:
            r = _get(url, (8, 120), again=attempt > 0, params={'format': 'cdf'}, headers={'Accept': 'application/json'})
            if r.status_code == 404:          # CDAWeb answers 404 for a range with no data
                raise NoData(f"CDAWeb has no {dataset} data in this interval")
            r.raise_for_status()
            files = [f['Name'] for f in r.json().get('FileDescription') or [] if f.get('Name')]
            if not files:
                raise NoData(f"CDAWeb has no {dataset} data in this interval")
            answer = _get(files[0], (8, 120))
            answer.raise_for_status()
            return answer.content
        except Unreachable as e:
            if attempt or not e.__cause__:          # no cause: not even tried, because it was down a moment ago
                raise
            time.sleep(2)
        except requests.exceptions.RequestException as e:
            busy = isinstance(e, requests.exceptions.HTTPError) and e.response.status_code in (429, 500, 502, 503, 504)
            if attempt or not busy:
                raise explained(e, "CDAWeb") from e
            time.sleep(3)


def fetch(inst: str, product: str, probe: str, coord: str, trange) -> str:
    """Path of the CDF file with one product over an interval, downloaded unless it is on disk."""
    t0, t1 = pd.Timestamp(trange[0]), pd.Timestamp(trange[1])
    dataset, variables = dataset_id(inst, probe), _variables(inst, product, probe, coord)
    path = _request_path(dataset, variables, t0, t1)
    if path.startswith(EXAMPLE_DIR):
        return path
    if os.path.exists(path):
        os.utime(path)           # the cache deletes the files used longest ago
    else:
        _write(path, _ask_cdaweb(dataset, variables, t0, t1))
        _trim_cache('cdaweb')
    return path


def prefetch(items: list):
    """Download several products side by side. Errors are left to the loader, which asks again and reports them."""
    from concurrent.futures import ThreadPoolExecutor

    def one(it):
        try:
            fetch(it['inst'], it['product'], it['probe'], it['coord'], it['trange'])
        except (DataError, OSError) as e:
            log.info("Not fetched ahead: %s", e)
    wanted = [it for it in items if it['inst'] != 'orbit' and it['probe'] in INSTRUMENTS[it['inst']].craft
              and not on_disk(it)]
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


def _values(cdf, name: str, dtype=np.float64) -> np.ndarray:
    v = np.asarray(cdf.varget(name), dtype=dtype)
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


def _vector_frame(t: np.ndarray, y: np.ndarray, sym: str) -> pd.DataFrame:
    names = [f"{sym}{c}" for c in 'xyz'[:y.shape[1]]]
    df = pd.DataFrame(y, index=pd.DatetimeIndex(t.astype('datetime64[ns]'), name='time'), columns=names)
    df[f"{sym}t"] = np.sqrt((y ** 2).sum(axis=1))
    return df


def _waveform(cdf, name: str, product: str, trange, short: str) -> tuple:
    """(times, values) of MSC or EFI, divided by the response of the sensor."""
    from physics import remove_response
    dt = 1 / WAVEFORM_HZ
    t, y = _epoch(cdf.varget('Epoch')), _values(cdf, name)
    if y.ndim == 3:                  # MSC: packets of 1024 samples with one time each
        t = (t[:, None] + np.atleast_1d(np.squeeze(cdf.varget('EpochOffset'))).astype(np.int64)[None, :]).ravel()
        y = y.reshape(-1, y.shape[2])
    t, y = _steady(t, y, dt)
    bad = ~np.isfinite(y).all(axis=1)
    if bad.all():
        raise NoData(f"{short} has no data in this frame here: the attitude of the spacecraft is not final yet",
                     "Choose the TSCS frame, which does not need it.")
    t, y = t[~bad], y[~bad]
    shortest = 2.0 if product == 'roi' else 0.4              # back-orbit snapshots last 0.5 s
    t, y = _clip(t, y, trange, f"{short} data")
    parts = [(a, b) for a, b in stretches(t, dt) if (b - a) * dt >= shortest]
    if not parts:
        raise NoData(f"{short} has only back-orbit snapshots of 0.5 s in this interval",
                     "Pick a region of interest (ROI) from the list, where the waveform has no gaps.")
    corrected = [remove_response(y[a:b], dt, short) for a, b in parts]
    return np.concatenate([t[a:b] for a, b in parts]), np.concatenate(corrected).astype(np.float32)


def _spectra(cdf, flux: str, energy: str, trange, short: str) -> pd.DataFrame:
    """Energy spectra, averaged over the look directions that have data."""
    import warnings
    t, y = _epoch(cdf.varget('Epoch')), _values(cdf, flux, np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)          # an empty spectrum gives NaN
        y = np.nanmean(y, axis=2)
    t, y = _clip(*_steady(t, y, 0.001), trange, f"{short} spectra")
    energies = np.squeeze(_values(cdf, energy))
    if energies.ndim > 1:
        energies = np.nanmedian(energies, axis=tuple(k for k in range(energies.ndim) if energies.shape[k] != y.shape[1]))
    ok = np.isfinite(energies) & (energies > 0) & np.isfinite(y).any(axis=0)
    order = np.nonzero(ok)[0][np.argsort(energies[ok])]
    df = pd.DataFrame(y[:, order], index=pd.DatetimeIndex(t.astype('datetime64[ns]'), name='time'),
                      columns=[f"{e:.4g} eV" for e in energies[order]])
    df = df.loc[:, ~df.columns.duplicated()]
    df.attrs.update(kind='spectrogram', label='Energy flux', unit='eV/(cm² s sr eV)', energy_unit='eV',
                    energies=[float(e) for e in energies[order]][:df.shape[1]])
    return df


def _magic(cdf, names: tuple, product: str, coord: str, probe: str, trange) -> tuple:
    """MAGIC without the samples its team flags: magnetic torquers on, or no final attitude."""
    from physics import igrf_nec, nec_to_fac
    t, y, flag = _epoch(cdf.varget('Epoch')), _values(cdf, names[0]), np.asarray(cdf.varget(names[1])).ravel()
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

    Returns {name: DataFrame}; every frame carries attrs kind ('vector' or 'spectrogram'), label, unit, coord,
    instrument, product, probe and, for the wave sensors, lowest_hz."""
    import cdflib
    from physics import RESPONSE
    spec = INSTRUMENTS[inst]
    if product not in spec.products:
        raise DataError(f"unknown {spec.short} product '{product}'")
    if probe not in spec.craft:
        raise NoData(f"{craft(probe)} has no public {spec.short} data",
                     "Choose TRACERS 2. Its twin sensor on TRACERS 1 has no public data yet.")
    if coord not in coordinates(inst, product, probe):
        coord = coordinates(inst, product, probe)[0]
    if inst == 'orbit':
        df = positions(probe, trange[0], trange[1], coord)
    else:
        path, names = fetch(inst, product, probe, coord, trange), _variables(inst, product, probe, coord)
        try:
            with _reading(f"the {spec.short} file"):
                cdf = cdflib.CDF(path)
                if inst == 'mag':
                    t, y = _clip(*_steady(_epoch(cdf.varget(f"ts{probe}_l2_mag_16sps_epoch")), _values(cdf, names[0]), 1 / 16),
                                 trange, "MAG data")
                elif inst == 'magic':
                    t, y = _magic(cdf, names, product, coord, probe, trange)
                elif inst in ('msc', 'efi'):
                    t, y = _waveform(cdf, names[0], product, trange, spec.short)
                else:
                    energy = f"ts{probe}_l2_{inst}_energy"
                    df = _spectra(cdf, names[0], energy, trange, spec.short)
        except DamagedFile:
            if not path.startswith(EXAMPLE_DIR):
                os.unlink(path)
            raise
        if inst in ('mag', 'magic', 'msc'):
            df = _vector_frame(t, y, 'B')
            df.attrs.update(kind='vector', label='B' if product == 'b' else 'δB', unit='nT')
        elif inst == 'efi':
            df = _vector_frame(t, y * 1e3, 'E')
            df.attrs.update(kind='vector', label='δE', unit='mV/m')
    if inst in ('msc', 'efi'):
        df.attrs['lowest_hz'] = RESPONSE[spec.short][1]
    if df.attrs['kind'] == 'vector':
        df.attrs['coord'] = coord.upper()
    df.attrs.update(instrument=spec.short, product=product, probe=probe, level='' if inst == 'orbit' else 'L2')
    return {{'orbit': 'Position', 'ace': 'Electrons', 'aci': 'Ions'}.get(inst, spec.short): df}


# What exists on a day

def day_inventory(day: str) -> dict:
    """{(instrument, spacecraft): does CDAWeb have data of it on this UTC day}."""
    import requests
    from concurrent.futures import ThreadPoolExecutor
    d0 = pd.Timestamp(day)
    d1 = d0 + pd.Timedelta(days=1)
    wanted = [(k, p) for k, inst in INSTRUMENTS.items() if inst.dataset for p in inst.craft]

    def one(key):
        url = f"{CDAWEB_REST}/{dataset_id(*key)}/inventory/{d0:%Y%m%dT%H%M%SZ},{d1:%Y%m%dT%H%M%SZ}"
        r = _get(url, (8, 30), headers={'Accept': 'application/json'})
        if r.status_code == 404:
            return False
        r.raise_for_status()
        for found in r.json().get('InventoryDescription') or []:
            for span in found.get('TimeInterval') or []:
                a, b = (pd.Timestamp(span[x]).tz_localize(None) for x in ('Start', 'End'))
                if min(b, d1) - max(a, d0) > pd.Timedelta(minutes=1):        # files reach a few seconds into the next day
                    return True
        return False
    try:
        with ThreadPoolExecutor(3) as pool:
            return dict(zip(wanted, pool.map(one, wanted)))
    except requests.exceptions.RequestException as e:
        raise explained(e, "the data inventory of CDAWeb") from e


def roi_list(probe: str) -> pd.DataFrame:
    """Planned regions of interest of a spacecraft: start, end, orbit. The list is fetched again after 12 hours."""
    import requests
    path = _cache_path('roi', f"ts{probe}.csv")
    if not os.path.exists(path) or time.time() - os.path.getmtime(path) > 12 * 3600:
        try:
            r = requests.get(ROI_LIST.format(probe), timeout=(10, 60))
            r.raise_for_status()
            _write(path, r.content)
        except requests.exceptions.RequestException as e:
            if not os.path.exists(path):
                raise Unreachable("the list of regions of interest at the University of Iowa could not be reached",
                                  "You can still type the times of an interval. Try again in a few minutes.") from e
    with _reading("the list of regions of interest"):
        with open(path, 'rb') as f:
            df = pd.read_csv(io.BytesIO(f.read()), comment='#')
        out = pd.DataFrame({'start': pd.to_datetime(df['Start_Epoch']), 'end': pd.to_datetime(df['End_Epoch']),
                            'orbit': df['Orbit_Num'].astype(int)})
    return out.sort_values('start').reset_index(drop=True)


# Positions (SSCWeb) and the main field

def _positions_day(probe: str, day: pd.Timestamp):
    """Geographic, solar magnetic and GSM positions of one UTC day, one a minute, in km."""
    import requests
    url = f"{SSCWEB_REST}/tracers{probe}/{day:%Y%m%dT%H%M%SZ},{day + pd.Timedelta(days=1):%Y%m%dT%H%M%SZ}/geo,sm,gsm/"
    try:
        r = requests.get(url, headers={'Accept': 'application/json'}, timeout=(10, 60))
        if r.status_code == 404:
            return None
        r.raise_for_status()
        answer = r.json()
    except requests.exceptions.RequestException as e:
        raise explained(e, "the orbits at SSCWeb") from e
    plain = _without_types(answer)
    with _reading("the answer of SSCWeb"):
        data = plain['Result'].get('Data') or []
        if not data:
            return None
        times = pd.DatetimeIndex(pd.to_datetime(data[0]['Time'], utc=True)).tz_localize(None)
        cols = {f"{c['CoordinateSystem'].lower()}_{x}": c[x.upper()] for c in data[0]['Coordinates'] for x in 'xyz'}
    df = pd.DataFrame(cols, index=times.as_unit('ns'), dtype=np.float64)
    return df[df.index < day + pd.Timedelta(days=1)]


def _without_types(x):
    """SSCWeb writes every object as [name of its Java class, object]."""
    if isinstance(x, list):
        if len(x) == 2 and isinstance(x[0], str) and '.' in x[0] and x[0][:1].islower():
            return _without_types(x[1])
        return [_without_types(v) for v in x]
    return {k: _without_types(v) for k, v in x.items()} if isinstance(x, dict) else x


def orbit(probe: str, start, end) -> pd.DataFrame:
    """Positions with a margin of five minutes on both sides, in km."""
    a, b = pd.Timestamp(start) - pd.Timedelta(minutes=5), pd.Timestamp(end) + pd.Timedelta(minutes=5)
    days = _cached_days('orbit', f"ts{probe}", a, b, lambda d: _positions_day(probe, d), 30)
    if not days:
        raise NoData(f"SSCWeb has no orbit of {craft(probe)} for this interval", "Choose another time.")
    df = pd.concat(days).sort_index()
    df = df[~df.index.duplicated()].loc[a:b]
    if len(df) < 4:
        raise NoData(f"SSCWeb has no orbit of {craft(probe)} for this interval", "Choose another time.")
    return df


def position_at(probe: str, t_ns: np.ndarray) -> np.ndarray:
    """Geographic positions in km at any times, from a cubic spline through the minutes."""
    from scipy.interpolate import CubicSpline
    df = orbit(probe, pd.Timestamp(int(t_ns[0])), pd.Timestamp(int(t_ns[-1])))
    zero = df.index[0].value
    spline = CubicSpline((df.index.values.astype('datetime64[ns]').astype(np.int64) - zero) / 1e9,
                         df[['geo_x', 'geo_y', 'geo_z']].to_numpy())
    return spline((np.asarray(t_ns) - zero) / 1e9)


def positions(probe: str, start, end, coord: str) -> pd.DataFrame:
    """Position in R_E as a dataset of the app, one sample a minute and at least the two ends of the interval."""
    df = orbit(probe, start, end)
    a, b = pd.Timestamp(start).ceil('min'), pd.Timestamp(end).floor('min')
    df = df.loc[a:b] if len(df.loc[a:b]) > 1 else df
    out = df[[f"{coord}_{x}" for x in 'xyz']] / R_E_KM
    out.columns = ['X', 'Y', 'Z']
    out.index.name = 'time'
    out['R'] = np.sqrt((out.to_numpy() ** 2).sum(axis=1))
    out.attrs.update(kind='vector', label='R', unit='R_E')
    return out


def magnetic_place(df: pd.DataFrame) -> pd.DataFrame:
    """Magnetic latitude (°), magnetic local time (h), altitude (km) and dipole L of an orbit from orbit()."""
    x, y, z = (df[f"sm_{c}"].to_numpy() for c in 'xyz')
    r = np.sqrt(x * x + y * y + z * z)
    lat = np.degrees(np.arcsin(z / r))
    return pd.DataFrame({'mlat': lat, 'mlt': (12 + np.degrees(np.arctan2(y, x)) / 15) % 24, 'alt': r - R_E_KM,
                         'L': r / R_E_KM / np.cos(np.radians(lat)) ** 2}, index=df.index)


# OMNI solar wind (CDAWeb), for the page on the location

# 1-min OMNI, time-shifted to the bow shock nose (King and Papitashvili 2005)
OMNI_VARS = {
    'F': 'B', 'BX_GSE': 'Bx', 'BY_GSM': 'By_GSM', 'BZ_GSM': 'Bz_GSM', 'flow_speed': 'V', 'proton_density': 'n',
    'Pressure': 'Pdyn', 'Beta': 'beta', 'Mach_num': 'M_A', 'Mgs_mach_num': 'M_ms', 'SYM_H': 'SYM_H', 'AE_INDEX': 'AE',
}
_OMNI_FILL = {'n': 999, 'Pdyn': 99, 'M_A': 999, 'M_ms': 99, 'V': 9999, 'beta': 999}


def _omni_day(day: pd.Timestamp):
    """One UTC day of 1-min OMNI, fill values as NaN; None if not published."""
    import tempfile
    import cdflib
    try:
        raw = _ask_cdaweb('OMNI_HRO_1MIN', tuple(OMNI_VARS), day, day + pd.Timedelta(days=1))
    except NoData:
        return None
    with tempfile.NamedTemporaryFile(suffix='.cdf', delete=False) as tmp:
        tmp.write(raw)
    try:
        with _reading(f"OMNI of {day:%Y-%m-%d}"):
            cdf = cdflib.CDF(tmp.name)
            zvars = set(cdf.cdf_info().zVariables)
            times = cdflib.cdfepoch.to_datetime(cdf.varget('Epoch'))
            cols = {}
            for var, name in OMNI_VARS.items():
                if var not in zvars:
                    continue
                v = _values(cdf, var)
                fill = cdf.varattsget(var).get('FILLVAL')
                if fill is not None:
                    v[np.isclose(v, float(np.asarray(fill).ravel()[0]))] = np.nan
                v[np.abs(v) >= 9999] = np.nan           # fill values are runs of 9s
                if name in _OMNI_FILL:
                    v[v >= _OMNI_FILL[name]] = np.nan
                cols[name] = v
    finally:
        os.unlink(tmp.name)
    return pd.DataFrame(cols, index=pd.DatetimeIndex(times, name='time'))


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
                    df.attrs.update(instrument='CDF', product='', probe='', level='', coord=coord if arr.ndim == 2 else '')
                    out[v] = df
        if not out:
            raise NoData("the file has no time series with one value or a vector of 2 to 4 components per time",
                         "Choose another CDF file, or load the data with the form.")
        return out
    finally:
        os.unlink(path)
