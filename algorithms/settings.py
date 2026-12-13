"""Algorithm defaults."""
PACKAGE_VERSION = 'rmmp'
SIMULATION = dict(phi_range=(-200.0, 200.0), n_samples=1000, hankel_fraction=1/3)
RMMP_DEFAULTS = dict(n_samples=None, window=None, max_modes=8,
    singular_threshold=1e-5, amplitude_threshold=0.10,
    phi_range=(-200.0, 200.0), alpha_max=10.0, order=None, device='cpu')
MUSIC_DEFAULTS = dict(n_samples=None, max_modes=8, order=None,
    phi_range=(-200.0, 200.0), coarse_step=0.5, hankel_fraction=1/3,
    eigenvalue_floor=1e-12, minimum_peak_distance=1.0, device='cpu')
CLEAN_DEFAULTS = dict(phi_range=(-200.0, 200.0), grid_points=6001,
    fwhm=None, noise_std_fdf=0.0, cutoff=None, gain=0.1, max_iter=1000, prominence=0.05)
CRAFT_DEFAULTS = dict(mu=0.001, phi_max=200.0, grid_points=8192,
    phi_step=1.0, rtol=0.001, max_iter=1000, prominence=0.03, height=0.05,
    minimum_peak_separation=None)
PRECISION_POLICY = dict(rmmp='CPU float64/complex128 Gram; CUDA float32/complex64 direct SVD', music='float64/complex128',
    craft='float64/complex128',
    clean='float64/complex128',
    statistics='float64')


def craft_grid(factor=1):
    """Refine depth spacing at fixed lambda虏 spacing in the Fourier-extent branch."""
    base = CRAFT_DEFAULTS['grid_points']
    n = base * factor
    return dict(grid_points=n, phi_step=CRAFT_DEFAULTS['phi_step']*(base-1)/(n-1))
