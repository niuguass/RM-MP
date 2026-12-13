"""Spectrum preparation, peak extraction, and CSV output."""
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from algorithms.rmmp import Fit


@dataclass
class Profile:
    """Peaks ranked by amplitude; CLEAN/CRAFT use profile height."""
    phi: np.ndarray
    amplitude: np.ndarray
    grid: np.ndarray
    spectrum: np.ndarray
    order: int | None = None
    iterations: int = 0
    fit: Fit | None = None
    settings: dict | None = None  # Actual data-dependent CLEAN/CRAFT settings.


def profile_peaks(grid, spectrum, *, prominence=0.05, height=None, distance=None):
    magnitude = abs(spectrum)
    indices, _ = find_peaks(magnitude, prominence=prominence * magnitude.max(),
                           height=None if height is None else height * magnitude.max(),
                           distance=distance)
    indices = indices[np.argsort(magnitude[indices])[::-1]]
    return grid[indices], magnitude[indices]


def refine_peaks(grid, spectrum, phi):
    """Refine peaks within half a grid step."""
    result = np.asarray(phi).copy()
    magnitude = abs(spectrum)
    for j, position in enumerate(phi):
        i = int(np.argmin(abs(grid - position)))
        if 0 < i < len(grid) - 1:
            a, b, c = magnitude[i - 1:i + 2]
            denominator = a - 2 * b + c
            if denominator < 0:
                result[j] += np.clip(0.5 * (a - c) / denominator, -0.5, 0.5) * (grid[1] - grid[0])
    return result


def prepare(freq, q, u, q_error=None, u_error=None):
    """Mask invalid channels and sort by lambda²."""
    freq, q, u = (np.asarray(v, dtype=float) for v in (freq, q, u))
    if freq.ndim != 1 or q.shape != freq.shape or u.shape != freq.shape:
        raise ValueError("Supply matching one-dimensional frequency, Q and U arrays.")
    if (q_error is None) != (u_error is None):
        raise ValueError("Supply both Q and U errors.")
    valid = np.isfinite(freq) & (freq > 0) & np.isfinite(q) & np.isfinite(u)
    errors = q_error is not None and u_error is not None
    if errors:
        q_error, u_error = np.asarray(q_error), np.asarray(u_error)
        if q_error.shape != freq.shape or u_error.shape != freq.shape:
            raise ValueError("Channel error arrays must match the spectrum.")
        valid &= np.isfinite(q_error) & (q_error > 0) & np.isfinite(u_error) & (u_error > 0)
    indices = np.flatnonzero(valid)
    indices = indices[np.argsort((299792458.0 / freq[indices]) ** 2)]
    x = (299792458.0 / freq[indices]) ** 2
    if np.any(np.diff(x) <= 0):
        raise ValueError("Duplicate frequencies; supply distinct channels.")
    return x, (q + 1j * u)[indices], indices, (q_error[indices], u_error[indices]) if errors else None


def write_csv(path, rows, fields=None):
    path = Path(path)
    fields = list(rows[0]) if rows else fields
    if fields is None:
        raise ValueError("Cannot write empty rows without an explicit CSV schema.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
