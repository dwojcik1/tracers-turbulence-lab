"""
sources.py - Where the data come from

Every product is asked for at the TRACERS portal of the University of Iowa first: it has the most data and was the fastest
in tests, usually by a factor of 1.5 to 3. Then come the SPDF archive of NASA, with the same daily files, and CDAWeb. Daily
files are read in part, see remote_cdf.py, and CDAWeb cuts the time range out itself. All answers look the same: a dict of
arrays, {variable: values}.
"""

import io
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from errors import DamagedFile, DataError, NoData, Unreachable, combined

log = logging.getLogger(__name__)

CDAWEB = "https://cdaweb.gsfc.nasa.gov/WS/cdasr/1/dataviews/sp_phys/datasets"
SPDF = "https://spdf.gsfc.nasa.gov/pub/data"
IOWA = "https://tracers-portal.physics.uiowa.edu"
NAMES = {'cdaweb': 'CDAWeb', 'spdf': 'the SPDF archive', 'iowa': 'the TRACERS portal in Iowa', 'sscweb': 'SSCWeb'}

PAUSE_S = 120            # a server that failed is not asked again for this long while there is another one
LISTING_S = 6 * 3600     # how long the list of files in a folder is kept
WHOLE_AXIS = 400_000     # a time axis up to this length is read whole, a longer one is searched


@dataclass(frozen=True)
class Archive:
    """Where the daily files of a product are. {p} is the spacecraft, {d} a date."""
    spdf: str                        # folder at SPDF below tracers/tracers{p}, with one folder a year in it
    name: str                        # regular expression for the middle of the file name
    iowa: str = ''                   # folder at Iowa, '' when it is not there


# Requests

_slots = {}                 # host: at most two requests at a time, SPDF drops connections beyond that
_paused = {}                # host: time until which it is not asked
_lock = threading.Lock()
_local = threading.local()


def host_of(url: str) -> str:
    host = urlsplit(url).hostname or ''
    return next((k for k, v in (('cdaweb', 'cdaweb.'), ('spdf', 'spdf.'), ('sscweb', 'sscweb.'), ('iowa', 'uiowa.')) if v in host), host)


def _session():
    """One session a thread. It starts from an IPv4 address: the NASA servers also have IPv6 addresses that do not
    answer on every network, and waiting for them takes longer than the download."""
    import requests
    from requests.adapters import HTTPAdapter

    class IPv4(HTTPAdapter):
        def init_poolmanager(self, *args, **kwargs):
            super().init_poolmanager(*args, source_address=('0.0.0.0', 0), **kwargs)
    if not hasattr(_local, 'session'):
        _local.session = requests.Session()
        _local.session.mount('https://', IPv4())
    return _local.session


def available(host: str) -> bool:
    return time.monotonic() >= _paused.get(host, 0)


def get(url: str, read_s: float = 40, tries: int = 2, **kwargs):
    """A response with status 200 or 206. Raises NoData for 404 and Unreachable when the server does not answer; it is
    then left alone for a while."""
    import requests
    host = host_of(url)
    with _lock:
        slot = _slots.setdefault(host, threading.Semaphore(2))
    if not available(host):
        raise Unreachable(f"{NAMES.get(host, host)} could not be reached")
    for attempt in range(tries):
        try:
            with slot:
                r = _session().get(url, timeout=(5, read_s), **kwargs)
                r.content                        # the body belongs to the request: it can fail too
        except requests.exceptions.RequestException as e:
            log.info("%s: %s", url, e)
            _local.__dict__.pop('session', None)
            if attempt + 1 < tries:
                time.sleep(1)
                continue
            _paused[host] = time.monotonic() + PAUSE_S
            raise Unreachable(f"{NAMES.get(host, host)} could not be reached") from e
        if r.status_code == 404:
            raise NoData(f"{NAMES.get(host, host)} has no such data")
        if r.status_code in (429, 500, 502, 503, 504) and attempt + 1 < tries:
            time.sleep(2)
            continue
        if r.status_code not in (200, 206):
            raise Unreachable(f"{NAMES.get(host, host)} answered with error {r.status_code}")
        return r


def forget_failures():
    """Ask every server again, for a button that says so."""
    _paused.clear()


# CDAWeb

def from_cdaweb(dataset: str, variables: tuple, t0: pd.Timestamp, t1: pd.Timestamp) -> dict:
    """Variables of a dataset with their time axes and energies, cut by CDAWeb."""
    import tempfile
    import cdflib
    a, b = (t.strftime('%Y%m%dT%H%M%SZ') for t in (t0.floor('s'), t1.ceil('s')))
    answer = get(f"{CDAWEB}/{dataset}/data/{a},{b}/{','.join(variables)}", params={'format': 'cdf'},
                 headers={'Accept': 'application/json'}).json()
    files = [f['Name'] for f in answer.get('FileDescription') or [] if f.get('Name')]
    if not files:
        raise NoData("CDAWeb has no such data")
    content = get(files[0], read_s=120).content
    with tempfile.NamedTemporaryFile(suffix='.cdf', delete=False) as tmp:
        tmp.write(content)
    try:
        cdf = cdflib.CDF(tmp.name)
        return {v: np.asarray(cdf.varget(v)) for v in cdf.cdf_info().zVariables if cdf.varinq(v).Last_Rec >= 0
                and cdf.varinq(v).Data_Type_Description != 'CDF_CHAR'}
    except Exception as e:         # cdflib has no error class of its own
        log.exception("Cannot read the answer of CDAWeb for %s", dataset)
        raise DamagedFile(f"the answer of CDAWeb could not be read ({type(e).__name__})") from e
    finally:
        os.unlink(tmp.name)


# Archives with daily files

_listings = {}


def listing(url: str) -> list:
    """Names of the CDF files in a folder; an empty list when there is no such folder."""
    kept = _listings.get(url)
    if kept and time.monotonic() - kept[0] < LISTING_S:
        return kept[1]
    try:
        names = sorted(set(re.findall(r'href="(?:[^"]*/)?([^"/]+\.cdf)"', get(url).text)))
    except NoData:
        names = []
    _listings[url] = (time.monotonic(), names)
    return names


def _version(name: str) -> tuple:
    return tuple(int(x) for x in re.findall(r'\d+', name.rsplit('_v', 1)[-1]))


def daily_file(where: str, archive: Archive, probe: str, day: pd.Timestamp) -> str:
    """Address of the newest version of a daily file, or '' when there is none."""
    if where == 'spdf':
        folder = f"{SPDF}/tracers/tracers{probe}/{archive.spdf}/{day:%Y}/"
    elif archive.iowa:
        folder = f"{IOWA}/{archive.iowa.format(p=probe, d=day)}/"
    else:
        return ''
    pattern = re.compile(rf"ts{probe}_{archive.name}_{day:%Y%m%d}_v[\d.]+\.cdf")
    names = [n for n in listing(folder) if pattern.fullmatch(n)]
    return folder + max(names, key=_version) if names else ''


def remote(url: str):
    from remote_cdf import RemoteCDF

    def piece(first: int, last: int) -> tuple:
        r = get(url, headers={'Range': f"bytes={first}-{last}"}, tries=3)
        if r.status_code != 206:
            raise Unreachable(f"{NAMES.get(host_of(url))} does not send parts of files")
        return r.content, int(r.headers['Content-Range'].split('/')[1])
    return RemoteCDF(piece)


def cut(cdf, axis: str, variables: tuple, first: int, last: int, per_record: dict = {}) -> dict:
    """Records between two times of some variables, with the time axis. Variables without a record for each time, such
    as energies, come whole. per_record: how many records of a variable belong to one time."""
    n = cdf.records(axis)
    if n <= WHOLE_AXIS:
        times = cdf.read(axis).ravel()
        a, b = np.searchsorted(times, [first, last + 1])
    else:
        a, b = cdf.first_at(axis, first), cdf.first_at(axis, last + 1)
        times = None
    if a >= b:
        return {}
    out = {axis: cdf.read(axis, a, b).ravel() if times is None else times[a:b]}
    for v in variables:
        k = per_record.get(v, 1)
        out[v] = cdf.read(v, a * k, b * k) if cdf.records(v) == n * k else cdf.read(v)
    return out


def from_archive(where: str, archive: Archive, probe: str, axis: str, variables: tuple, t0: pd.Timestamp, t1: pd.Timestamp,
                 per_record: dict = {}) -> dict:
    """The same variables from the daily files of SPDF or Iowa."""
    from cdflib import cdfepoch
    first, last = (int(np.ravel(cdfepoch.compute_tt2000([t.year, t.month, t.day, t.hour, t.minute, t.second,
                                                         t.microsecond // 1000, t.microsecond % 1000, t.nanosecond]))[0])
                   for t in (t0, t1))
    parts, files = [], 0
    for day in pd.date_range(t0.normalize(), t1 - pd.Timedelta(nanoseconds=1), freq='D'):
        if url := daily_file(where, archive, probe, day):
            files += 1
            try:
                part = cut(remote(url), axis, variables, first, last, per_record)
            except DataError:
                raise
            except Exception as e:      # cdflib and zlib raise many kinds of errors for a damaged file
                log.exception("Cannot read %s", url)
                raise DamagedFile(f"a file of {NAMES[where]} could not be read ({type(e).__name__})") from e
            if part:
                parts.append(part)
    if not parts:
        raise NoData(f"{NAMES[where]} has {'no data in this interval' if files else 'no file of this day'}")
    steps = {k for k in parts[0] if k == axis or k in variables and len(parts[0][k]) == len(parts[0][axis]) * per_record.get(k, 1)}
    return {k: np.concatenate([p[k] for p in parts]) if k in steps else parts[0][k] for k in parts[0]}


# Fallback

def first_answer(attempts: list) -> tuple:
    """(name of the source, its answer) of the first attempt that works. attempts: [(source, function)]. Sources that
    failed a moment ago are tried last, and when all of them did they are asked again: the network may be back. Raises
    one error when there is no answer. CDAWeb takes its data from SPDF, so it is not asked for what SPDF does not have."""
    if not any(available(where) for where, _ in attempts):
        for where, _ in attempts:
            _paused.pop(where, None)
    errors = {}
    for where, ask in sorted(attempts, key=lambda a: not available(a[0])):
        if where == 'cdaweb' and isinstance(errors.get('spdf'), NoData):
            continue
        try:
            return where, ask()
        except DataError as e:
            log.info("%s: %s", where, e)
            errors[where] = e
    raise combined(list(errors.values()))


def packed(data: dict) -> bytes:
    """The arrays as a compressed file."""
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **data)
    return buffer.getvalue()


def unpacked(path: str) -> dict:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}
