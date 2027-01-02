"""
Waveforms of the search coil (MSC) and the electric field (EFI): the response of the sensors, and their spectrograms.
"""

import os

import numpy as np

from sunearthlab.errors import TOO_SHORT, DataError

_RESPONSE_DIR = os.path.join(os.path.dirname(__file__), 'assets', 'response')
RESPONSE = {'MSC': ('msc.csv', 3.0), 'EFI': ('efi_eac.csv', 8.0)}      # file, lowest frequency kept in Hz
PERIODS = 6            # a stretch must hold this many periods of a frequency: a snapshot of 0.5 s starts at 12 Hz


def sensor_response(instrument: str, component: int) -> tuple:
    """(frequencies, complex response) of one component, from the tables in the L2 files."""
    table = np.loadtxt(os.path.join(_RESPONSE_DIR, RESPONSE[instrument][0]), delimiter=',')
    i = 1 + 2 * min(component, (table.shape[1] - 1) // 2 - 1)
    return table[:, 0], table[:, i] + 1j * table[:, i + 1]


def edge_seconds(instrument: str) -> float:
    """How much to leave out at both ends of a waveform after remove_response. A test with known signals gives errors of
    1 to 3 times the signal in the first second and below 2 % after this time."""
    return PERIODS / RESPONSE[instrument][1]


def remove_response(x: np.ndarray, dt: float, instrument: str) -> np.ndarray:
    """A waveform (N, components) without gaps, divided by the response of its sensor in the frequency domain.

    The L2 waveforms are calibrated at one frequency. Below the lowest frequency kept, the response is so small that
    the division would only raise noise, so those frequencies are removed, and in a short snapshot those with fewer than
    PERIODS periods. Both ends are extended by their mirror
    image. The result is still wrong for about PERIODS periods of the lowest frequency at both ends, see edge_seconds."""
    from scipy import fft
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    lowest = max(RESPONSE[instrument][1], PERIODS / (n * dt))
    pad = min(n - 1, int(round(2.0 / dt)))
    size = fft.next_fast_len(n + 2 * pad, real=True)
    f = fft.rfftfreq(size, dt)
    keep = np.clip((f / lowest - 0.8) / 0.2, 0, 1)
    keep = 0.5 - 0.5 * np.cos(np.pi * keep)
    out = np.empty_like(x)
    for c in range(x.shape[1]):
        fr, h = sensor_response(instrument, c)
        resp = np.interp(f, fr, h.real) + 1j * np.interp(f, fr, h.imag)
        y = x[:, c] - x[:, c].mean()
        y = np.concatenate([2 * y[0] - y[pad:0:-1], y, 2 * y[-1] - y[-2:-pad - 2:-1]])
        gain = np.zeros(len(f), dtype=complex)
        on = keep > 0
        gain[on] = keep[on] / resp[on]
        out[:, c] = fft.irfft(fft.rfft(y, size) * gain, size)[pad:pad + n]
    return out


def wave_spectrogram(x: np.ndarray, t_ns: np.ndarray, dt: float, f_lo: float, columns: int = 1200, per_decade: int = 24):
    """Power of a waveform (N, components), summed over the components, against time and frequency.

    Hann windows of 1024 samples, averaged in time to at most `columns` and in frequency to log-spaced bins. Windows
    never cross a gap. Returns (times in ns, frequencies, PSD (times, frequencies))."""
    size = 1024
    cut = np.nonzero(np.diff(t_ns) > 1.5e9 * dt)[0] + 1
    starts = np.r_[0, cut]
    ends = np.r_[cut, len(t_ns)]
    first = np.concatenate([np.arange(a, b - size + 1, size // 2) for a, b in zip(starts, ends)])
    if not len(first):
        raise DataError(f"no stretch of {size} samples without a gap", TOO_SHORT)
    f = np.fft.rfftfreq(size, dt)
    edges = 10 ** np.arange(np.log10(f_lo), np.log10(f[-1]) + 1 / per_decade, 1 / per_decade)
    which = np.digitize(f, edges)
    bins = np.unique(which[(f >= f_lo)])
    lowest = np.concatenate([np.full(len(range(a, b - size + 1, size // 2)), PERIODS / ((b - a) * dt))
                             for a, b in zip(starts, ends)])           # filtered below it, see remove_response
    window = np.hanning(size)
    scale = 2 * dt / np.sum(window ** 2)
    spectra = np.empty((len(first), len(bins)), dtype=np.float64)
    for a in range(0, len(first), 512):
        block = x[first[a:a + 512, None] + np.arange(size)].astype(np.float64)
        block -= block.mean(axis=1, keepdims=True)
        power = (np.abs(np.fft.rfft(block * window[None, :, None], axis=1)) ** 2).sum(axis=2) * scale
        for k, b in enumerate(bins):
            spectra[a:a + 512, k] = power[:, (which == b) & (f >= f_lo)].mean(axis=1)
    centers = np.array([f[(which == b) & (f >= f_lo)].mean() for b in bins])
    spectra[centers[None, :] < lowest[:, None]] = np.nan
    middle = t_ns[first] + int(size / 2 * dt * 1e9)
    step = int(np.ceil(len(first) / columns))
    if step > 1:                      # average neighbors, but not across a gap
        group = np.concatenate([[0], np.cumsum(np.diff(middle) > 2e9 * size * dt)])
        slot = np.unique(group * (len(first) + 1) + np.arange(len(first)) // step, return_inverse=True)[1].ravel()
        count = np.bincount(slot)
        spectra = np.column_stack([np.bincount(slot, weights=spectra[:, k]) / count for k in range(spectra.shape[1])])
        offset = middle - middle[0]
        middle = middle[0] + (np.bincount(slot, weights=offset.astype(float)) / count).astype(np.int64)
    return middle, centers, spectra
