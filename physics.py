"""
physics.py - Analysis

Spectra, wavelets, statistics, increments, phase coherence, the response of the wave sensors and the IGRF field.
Nothing here is cached: the pages in views/ cache the results.
"""

import os
import re
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from errors import TOO_SHORT, DataError


@dataclass
class PSDResult:
    frequencies: np.ndarray
    power: np.ndarray
    sampling_frequency: float
    nperseg: int
    n_segments: int      # half-overlapping windows averaged, over all blocks


def compute_psd_welch(data: np.ndarray, times: np.ndarray) -> PSDResult:
    """Welch spectrum of a series with datetime64 times.

    Gaps split the series into blocks. Their spectra are averaged, weighted by the number of windows in each, so
    every window counts the same however the gaps fall."""
    from scipy import signal
    data, times = np.asarray(data).reshape(-1), np.asarray(times).reshape(-1)
    ok = np.isfinite(data) & ~np.isnat(times)
    data, times = data[ok], times[ok]
    if len(data) < 16:
        raise DataError(f"only {len(data)} valid samples, and a spectrum needs at least 16", TOO_SHORT)
    step = np.diff(times).astype('timedelta64[ns]').astype(float) / 1e9
    dt = np.median(step[step > 0]) if (step > 0).any() else 0
    if not dt:
        raise DataError("the times of the data do not increase", "The file is not usable for a spectrum. Choose another dataset.")
    blocks = np.split(data, np.nonzero(step > 1.5 * dt)[0] + 1)
    nperseg = max(min(max(map(len, blocks)) // 4, 16384), 64)
    overlap = nperseg // 2
    spectra, windows = [], []
    for block in blocks:
        if len(block) >= nperseg:
            f, p = signal.welch(block, fs=1 / dt, window='hann', nperseg=nperseg, noverlap=overlap, detrend='linear')
            spectra.append(p)
            windows.append((len(block) - overlap) // (nperseg - overlap))
    if not spectra:
        raise DataError(f"the longest stretch without a gap is too short: a spectrum needs {nperseg} samples in a row", TOO_SHORT)
    return PSDResult(f, np.average(spectra, axis=0, weights=windows), 1 / dt, nperseg, int(sum(windows)))


def find_target_alpha_range(f: np.ndarray, p: np.ndarray, target_alpha: float = -5/3, tolerance: float = 0.1,
                            local_tolerance: float = 0.5, min_decades: float = 0.3) -> Tuple[float, float, float]:
    """Widest frequency range whose spectral index is target_alpha within the tolerance.

    Every min_decades-wide stretch inside it must have a slope within local_tolerance, so a range cannot straddle
    a break. Returns (f_min, f_max, slope); raises DataError, naming the closest slope, when nothing qualifies.
    """
    x, y = log_bin_spectrum(f, p)
    m = max(4, int(round(min_decades * 20)) + 1)      # points in the shortest range
    if len(x) < m:
        raise DataError("the spectrum is too short for a fit", TOO_SHORT)

    def slope(i, j):
        dx = x[i:j] - x[i:j].mean()
        return float(dx @ y[i:j] / (dx @ dx))
    local = np.array([slope(i, i + m) for i in range(len(x) - m + 1)])
    good = np.abs(local - target_alpha) <= local_tolerance
    best = None
    for i in range(len(local)):
        for j in range(i + m, len(x) + 1):
            if not good[i] or not good[j - m]:
                break
            a = slope(i, j)
            if abs(a - target_alpha) <= tolerance and (best is None or x[j - 1] - x[i] > best[1] - best[0]):
                best = (x[i], x[j - 1], a)
    if best is None:
        k = int(np.argmin(np.abs(local - target_alpha)))
        raise DataError(f"no part of this spectrum at least {min_decades:g} decades wide has α = {target_alpha:.2f} "
                         f"± {tolerance:g}; the closest slope is {local[k]:.2f}, near {10 ** x[k + m // 2]:.3g} Hz",
                        "Look for that slope instead, or allow a larger difference with Within ±.")
    return float(10 ** best[0]), float(10 ** best[1]), best[2]


def histogram(x: np.ndarray, bins: int) -> Tuple[np.ndarray, np.ndarray, float]:
    """Probability density in equal bins: (centers, density, bin width)."""
    if len(x) == 0 or np.ptp(x) == 0:
        return np.array([]), np.array([]), 0.0
    density, edges = np.histogram(x, bins=bins, density=True)
    return (edges[:-1] + edges[1:]) / 2, density, float(edges[1] - edges[0])


# Kernel density estimate with a choice of kernel

KERNELS = {'gaussian': 'Gaussian', 'epanechnikov': 'Epanechnikov', 'uniform': 'Uniform (Boxcar)',
           'triangular': 'Triangular', 'cosine': 'Cosine', 'exponential': 'Exponential (Laplace)'}

# Half-width (compact kernels) or scale that gives each kernel the standard deviation 1
_KERNEL_WIDTH = {'gaussian': 1.0, 'epanechnikov': 5 ** 0.5, 'uniform': 3 ** 0.5, 'triangular': 6 ** 0.5,
                 'cosine': (1 - 8 / np.pi ** 2) ** -0.5, 'exponential': 0.5 ** 0.5}


def _kernel(name: str, u: np.ndarray) -> np.ndarray:
    """Kernel of standard deviation 1, not normalised."""
    a = np.abs(u) / _KERNEL_WIDTH[name]
    if name == 'gaussian':
        return np.exp(-0.5 * a * a)
    if name == 'exponential':
        return np.exp(-a)
    inside = {'uniform': 1.0, 'epanechnikov': 1 - a * a, 'triangular': 1 - a, 'cosine': np.cos(np.pi * a / 2)}[name]
    return np.where(a < 1, inside, 0.0)


def silverman_bandwidth(x: np.ndarray) -> float:
    """h = 0.9 min(sigma, IQR/1.34) n^(-1/5) (Silverman 1986)."""
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return 1.0
    q75, q25 = np.percentile(x, [75, 25])
    s = min(np.std(x, ddof=1), (q75 - q25) / 1.34) or np.std(x, ddof=1) or 1.0
    return 0.9 * s * len(x) ** (-0.2)


def kde_binned(data: np.ndarray, kernel: str = 'gaussian', bw_scale: float = 1.0) -> Tuple[np.ndarray, np.ndarray, float]:
    """Kernel density estimate of every sample, by linear binning and convolution: (x, density, h).

    h is the standard deviation of the kernel, whatever its shape, so all kernels smooth equally."""
    x = np.asarray(data, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 2 or np.ptp(x) == 0:
        return np.array([]), np.array([]), 0.0
    h = silverman_bandwidth(x) * bw_scale
    reach = {'gaussian': 5, 'exponential': 10}.get(kernel, 1.0) * _KERNEL_WIDTH[kernel] * h
    lo, hi = x.min() - reach, x.max() + reach
    n_points = int(np.clip(np.ceil(8 * (hi - lo) / h), 512, 1 << 14))      # heavy tails need a fine grid
    grid = np.linspace(lo, hi, n_points)
    dx = grid[1] - grid[0]
    pos = (x - lo) / dx              # each sample shares its weight between the two nearest nodes
    i = np.clip(np.floor(pos).astype(int), 0, n_points - 2)
    w = pos - i
    counts = np.bincount(i, 1 - w, n_points) + np.bincount(i + 1, w, n_points)
    m = min(int(np.ceil(reach / dx)), (n_points - 1) // 2)
    from scipy.signal import fftconvolve
    dens = fftconvolve(counts, _kernel(kernel, np.arange(-m, m + 1) * dx / h), mode='same')
    dens[dens < 1e-12 * dens.max()] = 0           # rounding of the FFT
    return grid, dens / (dens.sum() * dx), h


# Interval statistics

def correlation_time(x: np.ndarray, dt: float) -> float:
    """Time for the autocorrelation of x to fall to 1/e (seconds). NaN if it never does.

    Gaps are filled by linear interpolation; the mean is removed first.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n = len(x)
    if n < 8:
        return float('nan')
    idx = np.arange(n)
    acf = np.zeros(n)
    for c in range(x.shape[1]):
        col = x[:, c]
        ok = np.isfinite(col)
        if ok.sum() < 8:
            continue
        col = np.interp(idx, idx[ok], col[ok])
        col = col - col.mean()
        f = np.fft.rfft(col, 2 * n)
        acf += np.fft.irfft(f * np.conj(f))[:n]
    if acf[0] <= 0:
        return float('nan')
    acf /= acf[0]
    below = np.nonzero(acf < np.exp(-1))[0]
    if not len(below):
        return float('nan')
    j = below[0]
    # Linear interpolation between j-1 and j
    a0, a1 = acf[j - 1], acf[j]
    frac = (a0 - np.exp(-1)) / (a0 - a1) if a0 != a1 else 0.0
    return float((j - 1 + frac) * dt)


def extended_statistics(x: np.ndarray, dt: float) -> Dict[str, float]:
    """Moments, robust spread and the effective sample size of one series."""
    from scipy import stats
    finite = x[np.isfinite(x)]
    n = len(finite)
    if n < 4:
        raise DataError(f"only {n} valid samples, and the statistics need at least 4", TOO_SHORT)
    mean = float(np.mean(finite))
    std = float(np.std(finite, ddof=1))
    p = np.percentile(finite, [1, 5, 25, 50, 75, 95, 99])
    tau_c = correlation_time(x, dt)
    duration = len(x) * dt
    n_eff = duration / tau_c if np.isfinite(tau_c) and tau_c > 0 else float('nan')
    n_eff = min(n_eff, n) if np.isfinite(n_eff) else n_eff
    skew = float(stats.skew(finite))
    kurt = float(stats.kurtosis(finite, fisher=False))
    return {
        'mean': mean, 'median': float(p[3]), 'std': std, 'rms': float(np.sqrt(np.mean(finite ** 2))),
        'min': float(finite.min()), 'max': float(finite.max()),
        'p1': float(p[0]), 'p5': float(p[1]), 'p95': float(p[5]), 'p99': float(p[6]),
        'iqr': float(p[4] - p[2]), 'mad': float(stats.median_abs_deviation(finite, scale='normal')),
        'cv': std / abs(mean) if mean else float('nan'),
        'skewness': skew, 'flatness': kurt,
        'skew_err': float(np.sqrt(6 / n_eff)) if np.isfinite(n_eff) and n_eff > 0 else float('nan'),
        'flat_err': float(np.sqrt(24 / n_eff)) if np.isfinite(n_eff) and n_eff > 0 else float('nan'),
        'tau_c': tau_c, 'n_eff': n_eff, 'n': n, 'n_nan': int(len(x) - n),
        'sem': std / np.sqrt(n_eff) if np.isfinite(n_eff) and n_eff > 0 else float('nan'),
    }


def data_quality(index: np.ndarray) -> Dict[str, float]:
    """Cadence, gaps and coverage of a time index (datetime64)."""
    t = np.asarray(index, dtype='datetime64[ns]').astype('int64') / 1e9
    if len(t) < 2:
        return {'dt': float('nan'), 'gaps': 0, 'gap_time': 0.0, 'coverage': float('nan'), 'duration': 0.0}
    d = np.diff(t)
    dt = float(np.median(d))
    gap = d > 1.5 * dt
    duration = float(t[-1] - t[0] + dt)
    gap_time = float(np.sum(d[gap] - dt))
    return {'dt': dt, 'gaps': int(gap.sum()), 'gap_time': gap_time,
            'coverage': 1 - gap_time / duration if duration > 0 else float('nan'),
            'duration': duration, 'longest_gap': float(d[gap].max() - dt) if gap.any() else 0.0}


# Increments, PVI, structure functions, scale-dependent kurtosis

def pvi_series(vectors: np.ndarray, lag: int, window: Optional[int] = None) -> Tuple[np.ndarray, float]:
    """Partial variance of increments (Greco et al. 2008, 2018).

    PVI = |dB| / sqrt(<|dB|^2>), dB = B(t + tau) - B(t), averaged over the whole interval or over a centered window
    of that many increments. Returns (pvi, RMS increment of the interval).
    """
    v = np.asarray(vectors, dtype=np.float64)
    if v.ndim == 1:
        v = v[:, None]
    if len(v) <= lag:
        return np.array([]), 0.0
    d2 = np.sum((v[lag:] - v[:-lag]) ** 2, axis=1)
    mag = np.sqrt(d2)
    rms = float(np.sqrt(np.nanmean(d2)))
    if window and window < len(d2):
        ok = np.isfinite(d2)
        c = np.concatenate([[0.0], np.cumsum(np.where(ok, d2, 0.0))])
        k = np.concatenate([[0], np.cumsum(ok)])
        half = window // 2
        i = np.arange(len(d2))
        lo, hi = np.clip(i - half, 0, len(d2)), np.clip(i + half + 1, 0, len(d2))
        with np.errstate(invalid='ignore', divide='ignore'):
            local = (c[hi] - c[lo]) / (k[hi] - k[lo])
        return mag / np.sqrt(local), rms
    return (mag / rms if rms > 0 else np.zeros_like(mag)), rms


def pvi_events(pvi: np.ndarray, times: np.ndarray, threshold: float, dt: float, max_events: int = 50):
    """Contiguous runs above threshold: list of dicts (peak time, peak PVI, duration s)."""
    above = np.isfinite(pvi) & (pvi > threshold)
    if not above.any():
        return [], 0
    edges = np.diff(np.concatenate([[0], above.astype(np.int8), [0]]))
    starts, ends = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]
    events = []
    for s, e in zip(starts, ends):
        j = s + int(np.argmax(pvi[s:e]))
        events.append({'time': times[j], 'peak': float(pvi[j]), 'duration': (e - s) * dt})
    events.sort(key=lambda ev: -ev['peak'])
    return events[:max_events], len(starts)


def log_lags(n: int, max_lag: Optional[int] = None, count: int = 40) -> np.ndarray:
    max_lag = max_lag or max(2, n // 10)
    return np.unique(np.logspace(0, np.log10(max(1, max_lag)), count).astype(int))


def structure_functions(vectors: np.ndarray, lags: np.ndarray, orders=(1, 2, 3, 4, 5, 6),
                        max_samples: int = 2_000_000) -> Dict[str, np.ndarray]:
    """Structure functions and scale-dependent kurtosis of a (N, ncomp) series.

    S_p = <|dB|^p> with |dB| the magnitude of the vector increment; K = <dB_i^4>/<dB_i^2>^2 per component and
    averaged (Gaussian 3). Long series use every k-th increment, at most max_samples per lag.
    """
    v = np.asarray(vectors, dtype=np.float64)
    if v.ndim == 1:
        v = v[:, None]
    n = len(v)
    out = {f'S{p}': np.full(len(lags), np.nan) for p in orders}
    out['K'] = np.full(len(lags), np.nan)
    out['K_comp'] = np.full((len(lags), v.shape[1]), np.nan)
    out['count'] = np.zeros(len(lags), dtype=np.int64)
    for i, lag in enumerate(lags):
        if lag >= n - 4:
            break
        d = v[lag:] - v[:-lag]
        step = max(1, len(d) // max_samples)
        d = d[::step]
        d = d[np.all(np.isfinite(d), axis=1)]
        if len(d) < 10:
            continue
        mag = np.sqrt(np.sum(d * d, axis=1))
        for p in orders:
            out[f'S{p}'][i] = np.mean(mag ** p)
        m2 = np.mean(d * d, axis=0)
        m4 = np.mean(d ** 4, axis=0)
        with np.errstate(invalid='ignore', divide='ignore'):
            kc = m4 / m2 ** 2
        out['K_comp'][i] = kc
        out['K'][i] = np.nanmean(kc)
        out['count'][i] = len(d)
    return out


def scaling_exponents(lags_s: np.ndarray, sf: Dict[str, np.ndarray], orders, tau_range,
                      ess: bool = False) -> Dict[int, Tuple[float, float]]:
    """zeta_p from log-log fits of S_p against tau (or against S_3 for extended self-similarity,
    Benzi et al. 1993). Returns {p: (zeta, std error)}."""
    from scipy import stats
    sel = (lags_s >= tau_range[0]) & (lags_s <= tau_range[1])
    res = {}
    for p in orders:
        y = sf[f'S{p}'][sel]
        x = sf['S3'][sel] if ess else lags_s[sel]
        ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        if ok.sum() < 3:
            res[p] = (float('nan'), float('nan'))
            continue
        fit = stats.linregress(np.log10(x[ok]), np.log10(y[ok]))
        zeta = fit.slope if not ess else fit.slope  # relative to zeta_3 = 1 under ESS
        res[p] = (float(zeta), float(fit.stderr))
    return res


# Phase coherence index

def longest_block(values: np.ndarray, max_fill: int = 3) -> Tuple[np.ndarray, int, int]:
    """Longest stretch of a uniform (N, ncomp) series without a gap longer than max_fill samples.

    Shorter gaps inside it are filled by linear interpolation. Returns (block, first, last + 1)."""
    v = np.asarray(values, dtype=np.float64)
    if v.ndim == 1:
        v = v[:, None]
    good = np.nonzero(np.all(np.isfinite(v), axis=1))[0]
    if not len(good):
        return v[:0], 0, 0
    cut = np.nonzero(np.diff(good) > max_fill + 1)[0]
    first, last = good[np.r_[0, cut + 1]], good[np.r_[cut, len(good) - 1]]
    k = int(np.argmax(last - first))
    a, b = int(first[k]), int(last[k]) + 1
    block = v[a:b].copy()
    idx = np.arange(len(block))
    ok = np.all(np.isfinite(block), axis=1)
    if not ok.all():
        for c in range(block.shape[1]):
            block[~ok, c] = np.interp(idx[~ok], idx[ok], block[ok, c])
    return block, a, b


def close_series(x: np.ndarray, order: Optional[int]) -> np.ndarray:
    """Subtract a polynomial fit (None: nothing) and make the series close on itself.

    At most 2 % is trimmed so that both ends are at nearly the same level, and the line that joins them is
    subtracted. The length returned is even and suits a fast Fourier transform."""
    from scipy.fft import prev_fast_len
    x = np.asarray(x, dtype=np.float64)
    if order is not None:
        t = np.linspace(-1, 1, len(x))
        x = x - np.polyval(np.polyfit(t, x, order), t)
    n = prev_fast_len(len(x) - len(x) // 50, real=True)
    while n % 2:
        n = prev_fast_len(n - 1, real=True)
    a = int(np.argmin(np.abs(x[n - 1:] - x[:len(x) - n + 1])))
    x = x[a:a + n]
    return x - np.linspace(x[0], x[-1], n)


def phase_coherence(x: np.ndarray, lags: np.ndarray, n_copies: int = 100, detrend: Optional[int] = 3,
                    seed: int = 0, max_increments: int = 200_000, max_error: float = 0.25) -> Dict[str, np.ndarray]:
    """Phase coherence index of one gap-free series (Hada et al. 2003; Koga et al. 2007).

        C(τ) = (S_PRS − S_ORG) / (S_PRS − S_PCS),   S(τ) = ⟨|x(t + τ) − x(t)|⟩

    ORG is the series, PRS the mean of copies with the same amplitudes and random phases, PCS the copy with all
    phases equal. A jump between the ends of the series would alone give C of 0.4 to 0.8, so close_series removes it.
    Returns C, the band [lo, hi] of 95 % of the copies and err, their standard deviation; lags with err above
    max_error are NaN.
    """
    from scipy import fft
    x = close_series(x, detrend)
    x = x - x.mean()
    n = len(x)
    amp = np.abs(fft.rfft(x))
    amp[0] = 0.0
    lags = np.asarray(lags, dtype=int)

    def path(y):
        return np.array([np.mean(np.abs(y[lag:] - y[:-lag])[::max(1, (n - lag) // max_increments)]) for lag in lags])
    rng = np.random.default_rng(seed)
    s_copies = np.empty((n_copies, len(lags)))
    for i in range(n_copies):
        phase = np.exp(2j * np.pi * rng.random(len(amp)))
        phase[-1] = 1.0                      # the Nyquist term of an even series is real
        s_copies[i] = path(fft.irfft(amp * phase, n))
    s_org = path(x)
    s_pcs = path(np.roll(fft.irfft(amp.astype(complex), n), n // 2))       # its peak in the middle
    s_prs = s_copies.mean(axis=0)
    span = s_prs - s_pcs
    with np.errstate(invalid='ignore', divide='ignore'):
        c = (s_prs - s_org) / span
        spread = (s_prs - s_copies) / span
        err = spread.std(axis=0, ddof=1)
    lo, hi = np.percentile(spread, [2.5, 97.5], axis=0)
    bad = ~(np.isfinite(c) & (span > 0) & (err <= max_error))
    for a in (c, lo, hi):
        a[bad] = np.nan
    return {'C': c, 'lo': lo, 'hi': hi, 'err': err}


# Anisotropy in field-aligned coordinates

def variance_anisotropy(b: np.ndarray, b0_nt: float) -> Dict[str, float]:
    """Variance anisotropy of fluctuations in field-aligned coordinates, z along the background field of b0_nt.

    A = (σ²x + σ²y)/σ²z: 2 for isotropic fluctuations, much more for transverse ones. C = σ²z/Σσ²: the magnetic
    compressibility, since a small δB changes |B| by its parallel component. dB_B0 = sqrt(Σσ²)/B0."""
    v = np.asarray(b, dtype=np.float64)
    v = v[np.all(np.isfinite(v), axis=1)]
    var = np.var(v, axis=0)
    total = float(var.sum())
    return {'A': float((var[0] + var[1]) / var[2]) if var[2] > 0 else float('nan'),
            'C': float(var[2]) / total if total > 0 else float('nan'),
            'dB_B0': np.sqrt(total) / b0_nt if b0_nt > 0 else float('nan'), 'dB': np.sqrt(total)}


# Continuous wavelet transform (Morlet)

MORLET_W0 = 6.0
_FOURIER_FACTOR = 4 * np.pi / (MORLET_W0 + np.sqrt(2 + MORLET_W0 ** 2))   # period / scale


def morlet_cwt_power(x: np.ndarray, dt: float, freqs: np.ndarray) -> np.ndarray:
    """Morlet wavelet power as a spectral density, shape (len(freqs), N), float32.

    Normalized as in Torrence and Compo (1998) and multiplied by 2 dt, which matches a one-sided Welch spectrum on
    average. x: (N,) or (N, ncomp); the power of the components is summed. NaN are interpolated.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n = len(x)
    idx = np.arange(n)
    npad = 1 << int(np.ceil(np.log2(n)))
    omega = 2 * np.pi * np.fft.fftfreq(npad, dt)
    scales = 1.0 / (freqs * _FOURIER_FACTOR)
    power = np.zeros((len(freqs), n), dtype=np.float32)
    for c in range(x.shape[1]):
        col = x[:, c]
        ok = np.isfinite(col)
        if ok.sum() < 8:
            continue
        col = np.interp(idx, idx[ok], col[ok])
        col = col - col.mean()
        fx = np.fft.fft(col, npad)
        for k, s in enumerate(scales):
            psi = np.sqrt(2 * np.pi * s / dt) * np.pi ** -0.25 * np.exp(-0.5 * (s * omega - MORLET_W0) ** 2)
            psi[omega <= 0] = 0.0
            w = np.fft.ifft(fx * psi)[:n]
            power[k] += (w.real ** 2 + w.imag ** 2).astype(np.float32)
    return power * np.float32(2 * dt)


def cone_of_influence(n: int, dt: float) -> np.ndarray:
    """Lowest frequency (Hz) free of edge effects at each sample: e-folding time sqrt(2) s."""
    t = np.minimum(np.arange(n), np.arange(n)[::-1]) * dt + dt / 2
    return 1.0 / (_FOURIER_FACTOR * np.sqrt(2) * t)


# Spectral ranges: piecewise power laws without overlap

def log_bin_spectrum(f: np.ndarray, p: np.ndarray, per_decade: int = 20, counts: bool = False):
    """Average a spectrum in equal log-frequency bins (geometric means).

    Returns (log10 f, log10 p), and the number of spectral points in each bin when counts=True."""
    ok = (f > 0) & (p > 0) & np.isfinite(p)
    lf, lp = np.log10(f[ok]), np.log10(p[ok])
    if len(lf) < 4:
        return (lf, lp, np.ones(len(lf))) if counts else (lf, lp)
    edges = np.arange(lf.min(), lf.max() + 1.0 / per_decade, 1.0 / per_decade)
    which = np.digitize(lf, edges)
    xs, ys, ms = [], [], []
    for b in np.unique(which):
        m = which == b
        xs.append(lf[m].mean())
        ys.append(lp[m].mean())
        ms.append(int(m.sum()))
    if counts:
        return np.array(xs), np.array(ys), np.array(ms, dtype=np.float64)
    return np.array(xs), np.array(ys)


def _segment_cost(x, y, w):
    """Prefix sums so the weighted least-squares error of a line on x[i:j] costs O(1)."""
    c = lambda a: np.concatenate([[0.0], np.cumsum(a)])
    return c(w), c(w * x), c(w * y), c(w * x * x), c(w * x * y), c(w * y * y)


def _sse(S, i, j):
    n = S[0][j] - S[0][i]
    sx, sy, sxx, sxy, syy = (S[k][j] - S[k][i] for k in range(1, 6))
    vx = sxx - sx * sx / n
    if vx <= 0:
        return syy - sy * sy / n
    b = (sxy - sx * sy / n) / vx
    return max(0.0, syy - sy * sy / n - b * (sxy - sx * sy / n))


def without_lines(f: np.ndarray, p: np.ndarray, factor: float = 6.0, half_width: float = 1.25):
    """Spectrum without narrow lines, such as the spin tone and its harmonics.

    A point is dropped when it exceeds factor times the median of its neighborhood [f/half_width,
    f*half_width]. Below 20 frequency steps the neighborhood is too small to tell, so nothing is dropped."""
    f, p = np.asarray(f, dtype=float), np.asarray(p, dtype=float)
    keep = np.ones(len(f), dtype=bool)
    lo, hi = np.searchsorted(f, f / half_width), np.searchsorted(f, f * half_width, side='right')
    for i in np.nonzero(f >= 20 * (f[1] - f[0]))[0] if len(f) > 1 else ():
        step = max(1, (hi[i] - lo[i]) // 200)         # 200 neighbors are enough for a median
        keep[i] = p[i] <= factor * np.median(p[lo[i]:hi[i]:step])
    return f[keep], p[keep]


def spectral_breaks(f: np.ndarray, p: np.ndarray, max_ranges: int = 3, min_decades: float = 0.4,
                    min_slope_change: float = 0.4, f_lo: float = None, f_hi: float = None):
    """Split a spectrum into contiguous power-law ranges.

    The best split of the log-binned spectrum into k straight lines is found by dynamic programming, k by the
    Bayesian information criterion. Bins are weighted by their number of points (up to 30). Neighbors whose slopes
    differ by less than min_slope_change are joined, and a break is moved to where its two lines cross, if that is
    close. Returns [(f_start, f_end)] in Hz.
    """
    x, y, w = log_bin_spectrum(f, p, counts=True)
    sel = np.ones_like(x, dtype=bool)
    if f_lo:
        sel &= x >= np.log10(f_lo) - 1e-9
    if f_hi:
        sel &= x <= np.log10(f_hi) + 1e-9
    x, y, w = x[sel], y[sel], np.minimum(w[sel], 30.0)
    n = len(x)
    ends = [f_lo or 0.0, f_hi or np.inf]
    if n < 8:
        return [(10 ** x[0], 10 ** x[-1])] if n > 1 else []
    min_pts = max(4, int(round(min_decades * 20)))
    S = _segment_cost(x, y, w / w.mean())
    INF = float('inf')
    best = {}
    cost = [[INF] * (n + 1) for _ in range(max_ranges + 1)]
    back = [[-1] * (n + 1) for _ in range(max_ranges + 1)]
    cost[0][0] = 0.0
    for k in range(1, max_ranges + 1):
        for j in range(k * min_pts, n + 1):
            for i in range((k - 1) * min_pts, j - min_pts + 1):
                if cost[k - 1][i] == INF:
                    continue
                c = cost[k - 1][i] + _sse(S, i, j)
                if c < cost[k][j]:
                    cost[k][j], back[k][j] = c, i
        if cost[k][n] < INF:
            cuts, j = [], n
            for kk in range(k, 0, -1):
                i = back[kk][j]
                cuts.append((i, j))
                j = i
            best[k] = (cost[k][n], cuts[::-1])
    if not best:
        return [(max(10 ** x[0], ends[0]), min(10 ** x[-1], ends[1]))]
    bic = {k: n * np.log(max(c, 1e-12) / n) + 3 * k * np.log(n) for k, (c, _) in best.items()}
    segs = best[min(bic, key=bic.get)][1]

    def line(i, j):
        return np.polyfit(x[i:j], y[i:j], 1, w=np.sqrt(w[i:j]))
    while len(segs) > 1:
        change = [abs(line(*segs[a])[0] - line(*segs[a + 1])[0]) for a in range(len(segs) - 1)]
        a = int(np.argmin(change))
        if change[a] >= min_slope_change:
            break
        segs = segs[:a] + [(segs[a][0], segs[a + 1][1])] + segs[a + 2:]
    edges = [x[0]]
    for (i, j), (k, m) in zip(segs[:-1], segs[1:]):
        cut = 0.5 * (x[j - 1] + x[k])
        (s1, c1), (s2, c2) = line(i, j), line(k, m)
        cross = (c2 - c1) / (s1 - s2)
        edges.append(cross if abs(cross - cut) <= 0.15 else cut)
    edges.append(x[-1])
    return [(float(10 ** a), float(10 ** b)) for a, b in zip(edges[:-1], edges[1:])]


def fit_range(f: np.ndarray, p: np.ndarray, lo: float, hi: float):
    """Power-law fit on the log-binned spectrum within [lo, hi]: (alpha, stderr, A)."""
    from scipy import stats
    x, y = log_bin_spectrum(f, p)
    m = (x >= np.log10(lo) - 1e-9) & (x <= np.log10(hi) + 1e-9)
    if m.sum() < 3:
        raise DataError("the range holds fewer than 3 points of the averaged spectrum", "Make the range wider.")
    r = stats.linregress(x[m], y[m])
    return float(r.slope), float(r.stderr), float(10 ** r.intercept)


# Level of one component in quiet intervals, per sqrt(Hz): pT for MAG and MSC, µV/m for EFI. Measured for this app in
# the public data of TRACERS 2: the 5th percentile of short spectra from December 2025 to August 2026 (MAG: two days,
# MSC: three 6 h intervals, EFI: two), times 2 for the scatter of a spectrum averaged over three windows. It agrees
# within about 20 % between the dates.
INSTRUMENT_NOISE = {
    'MAG': ((0.5, 115.0), (1.0, 65.0), (2.0, 54.0), (3.0, 44.0), (5.0, 38.0), (8.0, 34.0)),
    'MSC': ((4.0, 17.5), (8.0, 2.7), (16.0, 1.4), (20.0, 1.25), (30.0, 0.9), (40.0, 0.65), (80.0, 0.36), (150.0, 0.23),
            (300.0, 0.14), (500.0, 0.11), (700.0, 0.11), (900.0, 0.13), (1000.0, 0.15)),
    'EFI': ((8.0, 22.0), (16.0, 5.3), (20.0, 3.3), (30.0, 2.4), (40.0, 1.8), (80.0, 1.1), (150.0, 1.05), (300.0, 0.9),
            (500.0, 0.9), (700.0, 1.0), (1000.0, 1.2))}


def noise_spectrum(instrument: str, f: np.ndarray, components: int = 1) -> Optional[np.ndarray]:
    """Quiet level of the instrument as a PSD, in nT²/Hz or (mV/m)²/Hz, for a variable summed over components, or
    None. Not extrapolated: NaN outside the measured frequencies."""
    if instrument not in INSTRUMENT_NOISE:
        return None
    fx, level = np.array(INSTRUMENT_NOISE[instrument]).T
    f = np.asarray(f, dtype=float)
    density = 10 ** np.interp(np.log10(f), np.log10(fx), np.log10(level)) * 1e-3
    return np.where((f >= fx[0]) & (f <= fx[-1] * 1.05), components * density ** 2, np.nan)


def noise_onset(f: np.ndarray, p: np.ndarray, noise: Optional[np.ndarray], factor: float = 3.0) -> float:
    """Lowest frequency from which on the log-binned spectrum is below factor times the noise (inf: never).

    Up to a quarter of the bins above it may stand out, such as interference lines."""
    if noise is None:
        return float('inf')
    x, y = log_bin_spectrum(f, p)
    known = np.isfinite(noise)
    if not known.any():
        return float('inf')
    below = y <= np.interp(x, np.log10(f[known]), np.log10(noise[known]), left=-np.inf) + np.log10(factor)
    rest = np.cumsum(below[::-1])[::-1] / np.arange(len(x), 0, -1)       # share of the bins from here on
    start = np.nonzero(below & (rest >= 0.75))[0]
    return float(10 ** x[start[0]]) if len(start) else float('inf')


def _emission_onset(f: np.ndarray, p: np.ndarray, rise: float = 3.0) -> float:
    """Frequency of the minimum before the log-binned spectrum rises by more than this factor (inf: it never does)."""
    x, y = log_bin_spectrum(f, p)
    up = np.nonzero(y - np.minimum.accumulate(y) > np.log10(rise))[0]
    return float(10 ** x[int(np.argmin(y[:up[0]]))]) if len(up) else float('inf')


def fit_limits(f: np.ndarray, p: np.ndarray, f_nyquist: float, noise: Optional[np.ndarray] = None,
               waves: bool = False) -> tuple:
    """(lowest, highest, why the highest) frequency worth fitting.

    The first two frequency steps hold too few periods. Averaging on board and aliasing distort the top of the
    spectrum, so it ends at 0.75 of the Nyquist frequency, or where the instrument noise takes over. In the data of a wave
    sensor (waves) it also ends at the minimum below a separate emission, such as hiss, which is no part of a cascade."""
    lo, hi, why = max(float(f[0]), 3 * float(np.min(np.diff(f[:20])))), 0.75 * f_nyquist, "0.75 of the Nyquist frequency"
    if (start := noise_onset(f, p, noise)) < hi:
        hi, why = start, "the instrument noise"
    if waves and (start := _emission_onset(f, p)) < hi:
        hi, why = start, "the minimum below a separate emission"
    if hi < 3 * lo:                       # nothing would be left
        lo, hi, why = float(f[0]), float(f[-1]), "the end of the spectrum"
    return max(lo, float(f[0])), min(hi, float(f[-1])), why


# Response of the wave sensors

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


# Main field of the Earth

_E = 1.602176634e-19       # C
_AMU = 1.66053906660e-27   # kg
_IGRF_FILE = os.path.join(os.path.dirname(__file__), 'assets', 'igrf', 'igrf14coeffs.txt')
_IGRF_RADIUS = 6371.2      # km
_IONS = {'O+': 15.99437, 'He+': 4.00205, 'H+': 1.00728}      # mass in u


def gyrofrequencies(b_nt: float) -> Dict[str, float]:
    """{'O+': f_c, 'He+': f_c, 'H+': f_c} in Hz."""
    return {ion: _E * b_nt * 1e-9 / (2 * np.pi * mass * _AMU) for ion, mass in _IONS.items()}


def electron_gyrofrequency(b_nt: float) -> float:
    """In Hz."""
    return _E * b_nt * 1e-9 / (2 * np.pi * _MASS['e'])


def _igrf_coefficients(year: float) -> tuple:
    """Schmidt semi-normalized g, h (degree, order) of IGRF-14 at a decimal year."""
    with open(_IGRF_FILE, encoding='utf-8') as fh:
        rows = [line.split() for line in fh if line[:1] in 'gh' and line[1:2] == ' ']
        fh.seek(0)
        head = next(line.split() for line in fh if line.startswith('g/h'))
    epochs = [float(x) for x in head[3:] if re.fullmatch(r'\d{4}\.0', x)]
    last = epochs[-1]
    g, h = np.zeros((14, 14)), np.zeros((14, 14))
    for row in rows:
        n, m, values = int(row[1]), int(row[2]), [float(v) for v in row[3:]]
        main, change = values[:len(epochs)], values[len(epochs)]
        value = main[-1] + (year - last) * change if year >= last else np.interp(year, epochs, main)
        (g if row[0] == 'g' else h)[n, m] = value
    return g, h


def igrf_nec(times: np.ndarray, geo_km: np.ndarray) -> np.ndarray:
    """The IGRF-14 main field at geographic positions (N, 3) in km.

    Returns north, east and center (down) components in nT, in the geocentric frame that MAGIC calls NEC."""
    t = np.asarray(times, dtype='datetime64[ns]').astype(np.int64)
    year = 1970 + float(np.median(t)) / 1e9 / (365.2425 * 86400)
    g, h = _igrf_coefficients(year)
    x, y, z = np.asarray(geo_km, dtype=np.float64).T
    r = np.sqrt(x * x + y * y + z * z)
    ct = z / r
    st = np.maximum(np.sqrt(np.maximum(1 - ct * ct, 0)), 1e-9)
    phi = np.arctan2(y, x)
    # Schmidt semi-normalized Legendre functions and their derivatives in colatitude, by recursion
    p, dp = {(0, 0): np.ones_like(r)}, {(0, 0): np.zeros_like(r)}
    br, bt, bp = np.zeros_like(r), np.zeros_like(r), np.zeros_like(r)
    zero = np.zeros_like(r)
    for n in range(1, 14):
        ratio = (_IGRF_RADIUS / r) ** (n + 2)
        for m in range(n + 1):
            if m == n:
                k = np.sqrt((2 * n - 1) / (2 * n)) if n > 1 else 1.0
                p[n, m] = k * st * p[n - 1, n - 1]
                dp[n, m] = k * (st * dp[n - 1, n - 1] + ct * p[n - 1, n - 1])
            else:
                a, b = (2 * n - 1) / np.sqrt(n * n - m * m), np.sqrt(((n - 1) ** 2 - m * m) / (n * n - m * m))
                p[n, m] = a * ct * p[n - 1, m] - b * p.get((n - 2, m), zero)
                dp[n, m] = a * (ct * dp[n - 1, m] - st * p[n - 1, m]) - b * dp.get((n - 2, m), zero)
            c, s = np.cos(m * phi), np.sin(m * phi)
            part = g[n, m] * c + h[n, m] * s
            br += (n + 1) * ratio * part * p[n, m]
            bt -= ratio * part * dp[n, m]
            bp -= ratio * m * (-g[n, m] * s + h[n, m] * c) * p[n, m] / st
    return np.column_stack([-bt, bp, -br])


def nec_to_fac(v: np.ndarray, field: np.ndarray) -> np.ndarray:
    """Vectors from north, east, center to the field-aligned frame of the MAG files: z along the model field, y along
    z × R with R from the Earth to the spacecraft, x completes the right-handed set."""
    z = field / np.linalg.norm(field, axis=1, keepdims=True)
    y = np.cross(z, np.array([0.0, 0.0, -1.0]))
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    x = np.cross(y, z)
    return np.column_stack([np.einsum('ij,ij->i', v, e) for e in (x, y, z)])


def geo_to(frame: str, times: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """Vectors (N, 3) from geographic to solar magnetic ('sm') or geocentric solar magnetospheric ('gsm') coordinates.

    Direction of the Sun and sidereal time as in Hapgood (1992), dipole axis from IGRF-14."""
    t = np.asarray(times, dtype='datetime64[ns]').astype(np.int64) / 1e9
    days = t / 86400 - 10957.5                       # since noon of 1 January 2000
    century = days / 36525
    dipole = _dipole_axis(times)
    anomaly = np.radians(357.528 + 0.9856003 * days)
    longitude = np.radians(280.460 + 0.9856474 * days + 1.915 * np.sin(anomaly) + 0.020 * np.sin(2 * anomaly))
    tilt = np.radians(23.439 - 0.013 * century)
    right = np.arctan2(np.cos(tilt) * np.sin(longitude), np.cos(longitude))
    decl = np.arcsin(np.sin(tilt) * np.sin(longitude))
    sidereal = np.radians(280.46062 + 360.98564737 * days)
    sun = np.column_stack([np.cos(decl) * np.cos(right - sidereal), np.cos(decl) * np.sin(right - sidereal), np.sin(decl)])
    axis = np.broadcast_to(dipole, sun.shape)
    y = np.cross(axis, sun)
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    x, z = (np.cross(y, axis), axis) if frame == 'sm' else (sun, np.cross(sun, y))
    return np.column_stack([np.einsum('ij,ij->i', xyz, e) for e in (x, y, z)])


# External field of Tsyganenko (1996)

T96_VALID = {'Pdyn': (0.5, 10.0), 'SYM_H': (-100.0, 20.0), 'By_GSM': (-10.0, 10.0), 'Bz_GSM': (-10.0, 10.0)}


def t96_external(times: np.ndarray, geo_km: np.ndarray, pdyn: np.ndarray, dst: np.ndarray, by: np.ndarray,
                 bz: np.ndarray) -> np.ndarray:
    """Field of the magnetospheric currents in nT, solar magnetic coordinates, from the T96 model (Tsyganenko 1995, 1996).

    pdyn (nPa), dst (nT, SYM-H as its proxy), by and bz (GSM, nT) are the upstream conditions at the same times. Rows
    without them are NaN."""
    from geopack import t96
    gsm = geo_to('gsm', times, geo_km) / _IGRF_RADIUS
    # The dipole tilt is the angle of the dipole axis to the GSM z axis, positive toward the Sun
    axis = geo_to('gsm', times, np.broadcast_to(_dipole_axis(times), geo_km.shape))
    tilt = np.arcsin(np.clip(axis[:, 0], -1, 1))
    out = np.full(gsm.shape, np.nan)
    drivers = np.column_stack([pdyn, dst, by, bz]).astype(float)
    for i in np.nonzero(np.isfinite(drivers).all(axis=1) & np.isfinite(gsm).all(axis=1))[0]:
        out[i] = t96.t96([*drivers[i], 0, 0, 0, 0, 0, 0], tilt[i], *gsm[i])
    c, s = np.cos(tilt), np.sin(tilt)                # from GSM to SM: a rotation about y by the tilt
    return np.column_stack([c * out[:, 0] - s * out[:, 2], out[:, 1], s * out[:, 0] + c * out[:, 2]])


def _dipole_axis(times: np.ndarray) -> np.ndarray:
    """North end of the dipole axis in geographic coordinates, a unit vector."""
    t = np.asarray(times, dtype='datetime64[ns]').astype(np.int64)
    g, h = _igrf_coefficients(1970 + float(np.median(t)) / 1e9 / (365.2425 * 86400))
    axis = -np.array([g[1, 1], h[1, 1], g[1, 0]])
    return axis / np.linalg.norm(axis)


# Moments of the particles

_MASS = {'e': 9.1093837015e-31, 'p': 1.67262192369e-27}      # kg
_EV_TO_MW = _E * 1e4 * 1e3        # eV/(cm² s) to mW/m²


def particle_moments(flux: np.ndarray, energy: np.ndarray, species: str) -> Dict[str, np.ndarray]:
    """Moments of omnidirectional differential energy flux (N, energies) in eV/(cm² s sr eV), for an isotropic distribution.

    density (cm⁻³), temperature (eV, two thirds of the mean energy) and pressure (nPa) of the measured energies only, and
    the energy flux (mW/m²) and mean energy (eV) of the particles that come down in one hemisphere, over which an
    isotropic flux integrates to π. Negative values, left by the subtraction of the background, count as they are."""
    speed = np.sqrt(2 * np.asarray(energy) * _E / _MASS[species]) * 100        # cm/s
    flux = np.where(np.isfinite(flux), flux, 0.0)
    integral = lambda y: np.trapezoid(y, energy, axis=1)
    density = 4 * np.pi * integral(flux / energy / speed)
    content = 4 * np.pi * integral(flux / speed)                 # eV/cm³
    number, power = np.pi * integral(flux / energy), np.pi * integral(flux)
    with np.errstate(invalid='ignore', divide='ignore'):
        some = (density > 0) & (content > 0)
        down = (number > 0) & (power > 0)
        return {'density': density, 'temperature': np.where(some, 2 * content / (3 * density), np.nan),
                'pressure': 2 / 3 * content * _E * 1e6 * 1e9, 'energy_flux': power * _EV_TO_MW,
                'mean_energy': np.where(down, power / number, np.nan)}


def gyroradius_km(temperature_ev: float, b_nt: float, species: str) -> float:
    """Thermal gyroradius sqrt(2kT/m)/Ω."""
    m = _MASS[species]
    return float(np.sqrt(2 * temperature_ev * _E / m) / (_E * b_nt * 1e-9 / m)) / 1e3
