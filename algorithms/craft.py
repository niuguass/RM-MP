"""CRAFT grid embedding and peak extraction."""
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
from algorithms.settings import CRAFT_DEFAULTS
import torch

from algorithms._vendor import craft as upstream
from algorithms._vendor.craft import FT_1D as forward
from algorithms.common import Profile, profile_peaks
from algorithms.rmmp import resample


def reconstruct(x, observed, lower, upper, *, mu=CRAFT_DEFAULTS["mu"], phi_max=CRAFT_DEFAULTS["phi_max"],
                rtol=CRAFT_DEFAULTS["rtol"], max_iter=CRAFT_DEFAULTS["max_iter"]):
    if not np.any(observed):
        grid, spectrum = forward(x, observed)
        return grid, spectrum, 0
    log = StringIO()
    with redirect_stdout(log):
        grid, spectrum = upstream.reconstruct(x, observed, lower, upper,
            mu=mu, phi_max=phi_max, rtol=rtol, max_iter=max_iter, mode='F')
    iterations = int(log.getvalue().split()[-1])
    return grid, spectrum, iterations


def estimate(x, signal, *, mu=CRAFT_DEFAULTS["mu"], phi_max=CRAFT_DEFAULTS["phi_max"], grid_points=CRAFT_DEFAULTS["grid_points"],
             phi_step=CRAFT_DEFAULTS["phi_step"], rtol=CRAFT_DEFAULTS["rtol"], max_iter=CRAFT_DEFAULTS["max_iter"],
             prominence=CRAFT_DEFAULTS["prominence"], height=CRAFT_DEFAULTS["height"], minimum_peak_separation=CRAFT_DEFAULTS["minimum_peak_separation"]):
    x, signal = np.asarray(x, dtype=np.float64), np.asarray(signal, dtype=np.complex128)
    scale = float(np.sqrt(np.mean(abs(signal) ** 2)))
    if not np.isfinite(scale):
        raise ValueError("Supply a finite CRAFT spectrum.")
    normalized = signal / scale if scale > 0 else signal
    n = int(grid_points) + int(grid_points) % 2
    extent = max(1.05 * np.max(abs(x)), np.pi / (2 * phi_step))
    uniform = (np.arange(n) - n // 2) * (2 * extent / (n - 1))
    in_band = (uniform >= x[0]) & (uniform <= x[-1])
    embedded = np.zeros(n, dtype=complex)
    embedded[in_band] = resample(
        torch.as_tensor(x, dtype=torch.float64),
        torch.as_tensor(normalized, dtype=torch.complex128),
        torch.as_tensor(uniform[in_band], dtype=torch.float64)).numpy()
    grid, spectrum, iterations = reconstruct(uniform, embedded, x[0], x[-1],
        mu=mu, phi_max=phi_max, rtol=rtol, max_iter=max_iter)
    spectrum = spectrum * scale
    search = np.where(abs(grid) <= phi_max, spectrum, 0)
    distance = None
    if minimum_peak_separation is not None:
        if not np.isfinite(minimum_peak_separation) or minimum_peak_separation <= 0:
            raise ValueError("CRAFT peak separation must be positive or None.")
        distance = max(1, round(minimum_peak_separation / abs(grid[1] - grid[0])))
    peaks, heights = profile_peaks(grid, search, prominence=prominence, height=height, distance=distance)
    return Profile(peaks, heights, grid, spectrum, iterations=iterations, settings=dict(
        normalization='observed_complex_rms', observed_rms=scale, normalized_mu=float(mu),
        minimum_peak_separation=minimum_peak_separation, maximum_iterations=int(max_iter)))
