"""RM-Tools synthesis and Hogbom CLEAN."""
import numpy as np
from algorithms.settings import CLEAN_DEFAULTS
from RMutils.util_RM import do_rmclean_hogbom, do_rmsynth_planes, get_rmsf_planes

from algorithms.common import Profile, profile_peaks


def estimate(x, signal, *, phi_range=CLEAN_DEFAULTS["phi_range"], grid_points=CLEAN_DEFAULTS["grid_points"],
             fwhm=CLEAN_DEFAULTS["fwhm"], noise_std_fdf=CLEAN_DEFAULTS["noise_std_fdf"], cutoff=CLEAN_DEFAULTS["cutoff"], gain=CLEAN_DEFAULTS["gain"],
             max_iter=CLEAN_DEFAULTS["max_iter"], prominence=CLEAN_DEFAULTS["prominence"]):
    grid = np.linspace(*phi_range, grid_points)
    native = np.asarray(x, dtype=np.float64)
    phi = grid
    q = np.asarray(signal.real, dtype=np.float64)
    u = np.asarray(signal.imag, dtype=np.float64)
    if not np.any(q) and not np.any(u):
        return Profile(np.array([]), np.array([]), grid, np.zeros(len(grid), complex),
                       settings=dict(zero_input=True, cutoff=None, restoring_fwhm=None, beam_source='not_used'))
    threshold = cutoff if cutoff is not None else 3 * noise_std_fdf
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Supply a positive noise estimate or an explicit positive CLEAN cutoff.")
    weights = np.ones(len(native))
    reference = float(np.mean(native))
    # Match the upstream NUFFT sign convention.
    dirty = do_rmsynth_planes(q, u, native, -phi[::-1], weightArr=weights.copy(),
                             lam0Sq_m2=reference, nBits=64, eps=1e-12).FDFcube
    rmsf = get_rmsf_planes(native, phi, weightArr=weights, lam0Sq_m2=reference,
                          double=True, fitRMSF=False, nBits=64)
    width = float(2 * np.sqrt(3) / np.ptp(native)) if fwhm is None else float(fwhm)
    beam_source = 'nominal_2sqrt3_over_delta_lambda2' if fwhm is None else 'explicit'
    if not np.isfinite(width) or width <= 0:
        raise ValueError("CLEAN restoring FWHM must be finite and positive.")
    cleaned = do_rmclean_hogbom(dirty, phi, rmsf.RMSFcube, rmsf.phi2Arr,
        np.asarray(width), threshold, gain=gain,
        maxIter=max_iter, nBits=64, window=np.nan)
    peaks, heights = profile_peaks(grid, cleaned.cleanFDF, prominence=prominence)
    return Profile(peaks, heights, grid, cleaned.cleanFDF,
                   iterations=int(cleaned.iterCountArr), settings=dict(
                       cutoff=float(threshold), cutoff_source='explicit' if cutoff is not None else '3_sigma_fdf',
                       noise_std_fdf=float(noise_std_fdf), restoring_fwhm=width,
                       rmsf_fit_status=None, beam_source=beam_source))
