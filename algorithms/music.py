"""RM-MUSIC with MDL order selection."""
import numpy as np
from algorithms.settings import MUSIC_DEFAULTS
import torch

from algorithms.common import Profile
from algorithms.rmmp import Fit, resample


def select_order(eigenvalues, dimension, snapshots, max_modes):
    """MDL on the finite covariance spectrum."""
    values = np.maximum(eigenvalues[:snapshots], np.finfo(float).tiny)
    cap = min(max_modes, len(values) - 1, dimension - 1)
    roundoff = max(np.finfo(float).tiny, values[0] * np.finfo(float).eps * dimension)
    rank = np.count_nonzero(values > roundoff)
    if rank < len(values):
        return min(int(rank), cap)
    scores = []
    for k in range(cap + 1):
        noise = values[k:]
        ratio = np.exp(np.mean(np.log(noise))) / np.mean(noise)
        likelihood = -snapshots * len(noise) * np.log(max(ratio, np.finfo(float).tiny))
        penalty = 0.5 * k * (2 * dimension - k) * np.log(snapshots)
        scores.append(likelihood + penalty)
    return int(np.argmin(scores))


def golden_maximum(function, lower, upper, iterations=40):
    ratio = (np.sqrt(5.0) - 1.0) / 2.0
    left, right = float(lower), float(upper)
    x1, x2 = right - ratio * (right - left), left + ratio * (right - left)
    f1, f2 = function(x1), function(x2)
    for _ in range(iterations):
        if f1 < f2:
            left, x1, f1 = x1, x2, f2
            x2 = left + ratio * (right - left)
            f2 = function(x2)
        else:
            right, x2, f2 = x2, x1, f1
            x1 = right - ratio * (right - left)
            f1 = function(x1)
    return 0.5 * (left + right)


@torch.no_grad()
def estimate(x, signal, *, n_samples=MUSIC_DEFAULTS["n_samples"], max_modes=MUSIC_DEFAULTS["max_modes"], order=MUSIC_DEFAULTS["order"],
             phi_range=MUSIC_DEFAULTS["phi_range"], coarse_step=MUSIC_DEFAULTS["coarse_step"],
             hankel_fraction=MUSIC_DEFAULTS["hankel_fraction"], eigenvalue_floor=MUSIC_DEFAULTS["eigenvalue_floor"],
             minimum_peak_distance=MUSIC_DEFAULTS["minimum_peak_distance"], device=MUSIC_DEFAULTS["device"]):
    x, signal = np.asarray(x, dtype=float), np.asarray(signal, dtype=complex)
    n = len(x) if n_samples is None else n_samples
    if n < 4 or not 0 < hankel_fraction < 0.5 or max_modes < 1 or coarse_step <= 0:
        raise ValueError("Require N>=4, 0<fraction<0.5, positive max_modes and grid step.")
    target = np.linspace(x[0], x[-1], n)
    y = resample(torch.as_tensor(x, dtype=torch.float64, device=device),
                 torch.as_tensor(signal, dtype=torch.complex128, device=device),
                 torch.as_tensor(target, dtype=torch.float64, device=device)).cpu().numpy()
    snapshots = max(2, min(round(hankel_fraction * n), n - 2))
    dimension = n - snapshots
    h = np.lib.stride_tricks.sliding_window_view(y, dimension)[:snapshots].T
    if device == "cuda":
        tensor = torch.as_tensor(h.copy(), dtype=torch.complex128, device=device)
        values, vectors = torch.linalg.eigh((tensor @ tensor.mH) / snapshots)
        values, vectors = values.flip(0).cpu().numpy(), vectors.flip(1).cpu().numpy()
    else:
        values, vectors = np.linalg.eigh((h @ h.conj().T) / snapshots)
        values, vectors = values[::-1], vectors[:, ::-1]
    cap = min(max_modes, snapshots - 1, dimension - 1)
    if order is not None and not 1 <= order <= cap:
        raise ValueError("Fixed order exceeds the available signal subspace.")
    k = select_order(values, dimension, snapshots, max_modes) if order is None else order
    reference = float(np.mean(x))
    if k == 0:
        empty = np.array([], dtype=float)
        fit = Fit(empty, empty, np.array([], dtype=complex), reference, 0, native_mean=reference)
        return Profile(empty, empty, empty, empty, order=0, fit=fit)
    noise = vectors[:, k:]
    weights = 1 / np.maximum(values[k:], max(values[0] * eigenvalue_floor, np.finfo(float).tiny))
    coordinates = target[:dimension] - target[0]
    alias = np.pi / (2 * (target[1] - target[0]))
    lower, upper = max(phi_range[0], -alias), min(phi_range[1], alias)
    if lower >= upper:
        raise ValueError("Requested depth interval does not overlap the sampling interval.")
    grid = np.arange(lower, upper + 0.5 * coarse_step, coarse_step)
    if device == "cuda":
        steering = torch.exp(2j * torch.as_tensor(coordinates[:, None] * grid[None, :], device=device))
        projected = torch.as_tensor(noise.copy(), device=device).mH @ steering
        denominator = (abs(projected).square() * torch.as_tensor(weights[:, None], device=device)).sum(0)
        spectrum = denominator.clamp(min=torch.finfo(torch.float64).tiny).reciprocal().cpu().numpy()
    else:
        projected = noise.conj().T @ np.exp(2j * coordinates[:, None] * grid[None, :])
        spectrum = 1 / np.maximum((abs(projected) ** 2 * weights[:, None]).sum(0), np.finfo(float).tiny)
    spectrum /= spectrum.max()
    interior = np.flatnonzero((spectrum[1:-1] > spectrum[:-2]) & (spectrum[1:-1] >= spectrum[2:])) + 1
    indices = (np.array([0]) if len(grid) == 1 else
               np.r_[([0] if spectrum[0] > spectrum[1] else []), interior,
                     ([len(grid) - 1] if spectrum[-1] > spectrum[-2] else [])].astype(int))
    selected = []
    for i in indices[np.argsort(spectrum[indices])[::-1]]:
        if all(abs(grid[i] - grid[j]) >= minimum_peak_distance for j in selected):
            selected.append(i)
        if len(selected) == k:
            break

    def value_at(phi):
        projected = noise.conj().T @ np.exp(2j * phi * coordinates)
        return 1 / max(float((abs(projected) ** 2 * weights).sum()), np.finfo(float).tiny)

    phi = np.array([golden_maximum(value_at, grid[max(0, i - 1)], grid[min(len(grid) - 1, i + 1)])
                    for i in selected])
    design = np.exp(2j * (x[:, None] - reference) * phi[None, :])
    coefficient = np.linalg.lstsq(design, signal, rcond=None)[0]
    priority = np.argsort(-abs(coefficient), kind="stable")
    phi, coefficient = phi[priority], coefficient[priority]
    fit = Fit(phi, np.zeros(len(phi)), coefficient, reference, k, native_mean=reference)
    return Profile(phi, abs(coefficient), grid, spectrum, order=k, fit=fit)
