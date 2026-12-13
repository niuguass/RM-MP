"""RM-MP pole estimation."""
from dataclasses import dataclass

import numpy as np
from algorithms.settings import RMMP_DEFAULTS
import torch


@dataclass
class Fit:
    phi: np.ndarray
    alpha: np.ndarray
    coefficient: np.ndarray
    reference: float
    order: int
    native_mean: float

    @property
    def mean_amplitude(self):
        """Evaluate each retained mode at the mean valid native lambda squared."""
        return abs(self.coefficient) * np.exp(self.alpha * (self.native_mean - self.reference))

    @property
    def primary(self):
        return float(self.phi[np.argmax(self.mean_amplitude)]) if len(self.phi) else np.nan

    def predict(self, x):
        basis = np.exp((np.asarray(x)[:, None] - self.reference) * (self.alpha + 2j * self.phi))
        return basis @ self.coefficient


def resample(x, y, target):
    """Interpolate amplitude and wrapped phase."""
    right = torch.searchsorted(x, target).clamp(1, len(x) - 1)
    weight = (target - x[right - 1]) / (x[right] - x[right - 1])
    left_y, right_y = y[..., right - 1], y[..., right]
    increment = (torch.angle(right_y) - torch.angle(left_y) + torch.pi) % (2 * torch.pi) - torch.pi
    amplitude = abs(left_y) * (1 - weight) + abs(right_y) * weight
    return amplitude * torch.exp(1j * (torch.angle(left_y) + increment * weight))


def signal_subspace(h, cap):
    """Use direct SVD in single precision, Gram decomposition in double."""
    if h.dtype == torch.complex64:
        u, s, _ = torch.linalg.svd(h, full_matrices=False)
        return u[..., :cap], s[..., :cap]
    if h.shape[-2] >= h.shape[-1]:
        eigenvalues, vectors = torch.linalg.eigh(h.mH @ h)
        s = eigenvalues[..., -cap:].flip(-1).clamp(min=0).sqrt()
        v = vectors[..., -cap:].flip(-1)
        u = (h @ v) / s.clamp(min=torch.finfo(s.dtype).eps).unsqueeze(-2)
    else:
        eigenvalues, vectors = torch.linalg.eigh(h @ h.mH)
        s = eigenvalues[..., -cap:].flip(-1).clamp(min=0).sqrt()
        u = vectors[..., -cap:].flip(-1)
    return u, s


@torch.no_grad()
def estimate(x, signal, *, n_samples=RMMP_DEFAULTS["n_samples"], window=RMMP_DEFAULTS["window"], max_modes=RMMP_DEFAULTS["max_modes"],
             singular_threshold=RMMP_DEFAULTS["singular_threshold"], amplitude_threshold=RMMP_DEFAULTS["amplitude_threshold"],
             phi_range=RMMP_DEFAULTS["phi_range"], alpha_max=RMMP_DEFAULTS["alpha_max"],
             order=RMMP_DEFAULTS["order"], device=RMMP_DEFAULTS["device"]):
    """Fit signal[N] or signal[B,N] on ascending x[N]; coefficients refer to x[0]."""
    native = np.asarray(x, dtype=np.float64)
    device = torch.device(device)
    real_dtype, complex_dtype = ((torch.float32, torch.complex64) if device.type == "cuda"
                                 else (torch.float64, torch.complex128))
    y = torch.as_tensor(signal, dtype=complex_dtype, device=device)
    if native.ndim != 1 or y.ndim not in (1, 2) or y.shape[-1] != len(native):
        raise ValueError("Use x[N] and signal[N] or signal[B,N].")
    if not np.isfinite(native).all() or np.any(np.diff(native) <= 0) or not torch.isfinite(y).all():
        raise ValueError("Supply finite spectra on distinct, ascending coordinates.")
    single = y.ndim == 1
    y = y.unsqueeze(0) if single else y
    n = len(native) if n_samples is None else n_samples
    l = max(2, n // 3) if window is None else window
    if len(native) < 2 or n < 4 or not 2 <= l <= n - 2 or max_modes < 1:
        raise ValueError("Require at least two native points, N>=4, 2<=L<=N-2 and max_modes>=1.")
    target = np.linspace(native[0], native[-1], n)
    dt = target[1] - target[0]
    native_t = torch.as_tensor(native, dtype=real_dtype, device=device)
    target_t = torch.as_tensor(target, dtype=real_dtype, device=device)

    y = resample(native_t, y, target_t)
    h = y.unfold(-1, l + 1, 1)

    # Truncate the subspace before extracting poles.
    cap = min(max_modes, n - l - 1, l + 1)
    u, s = signal_subspace(h, cap)
    orders = (s / s[:, :1].clamp(min=torch.finfo(s.dtype).tiny) > singular_threshold).sum(-1)
    if order is not None:
        if not 1 <= order <= cap:
            raise ValueError("Fixed order must lie between one and the subspace cap.")
        orders[:] = order
    phi = torch.full((len(y), cap), np.nan, dtype=real_dtype, device=device)
    alpha = phi.clone()
    coefficient = torch.full((len(y), cap), complex(np.nan, 0), dtype=complex_dtype, device=device)
    powers = torch.arange(n, dtype=real_dtype, device=device).view(1, -1, 1)

    for rank in torch.unique(orders).tolist():
        if rank == 0:
            continue
        rows = torch.nonzero(orders == rank, as_tuple=True)[0]
        basis = u[rows, :, :rank]
        shift = torch.linalg.lstsq(basis[:, :-1], basis[:, 1:]).solution
        poles = torch.linalg.eigvals(shift)
        log_poles = torch.log(poles)
        phi[rows, :rank] = log_poles.imag / (2 * dt)
        alpha[rows, :rank] = log_poles.real / dt
        design = poles.unsqueeze(1) ** powers
        coefficient[rows, :rank] = torch.linalg.lstsq(design, y[rows].unsqueeze(-1)).solution.squeeze(-1)


    native_mean = float(native.mean())
    amplitude = abs(coefficient) * torch.exp(alpha * (native_mean - native[0]))
    finite = torch.isfinite(phi) & torch.isfinite(alpha) & torch.isfinite(amplitude)

    alias = np.pi / (2 * dt)
    lower, upper = max(phi_range[0], -alias), min(phi_range[1], alias)
    valid = finite & (phi >= lower) & (phi <= upper) & (alpha.abs() <= alpha_max)
    largest = torch.where(valid, amplitude, 0).amax(-1, keepdim=True)
    keep = (finite & (phi >= lower) & (phi <= upper)
            & (amplitude >= amplitude_threshold * largest) & (alpha.abs() <= alpha_max))

    fits = [Fit(phi[i, mask].cpu().numpy(), alpha[i, mask].cpu().numpy(),
                coefficient[i, mask].cpu().numpy(), float(target[0]), int(orders[i]), native_mean)
            for i, mask in enumerate(keep)]
    return fits[0] if single else fits
