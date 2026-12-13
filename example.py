"""Simulate a polarization spectrum and plot its RM-MP components."""

import argparse
from pathlib import Path

import numpy as np

from algorithms import rmmp


def plot_fdf(phi, amplitude, fit, output, show):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    height = np.abs(fit.coefficient)
    ax.vlines(phi, 0, amplitude, color="0.55", ls="--", lw=1)
    ax.plot(phi, amplitude, "o", mfc="white", mec="0.4", ms=7, label="Input")
    ax.vlines(fit.phi, 0, height, color="black", lw=1)
    ax.plot(fit.phi, height, "k.", ms=5, label="RM-MP")
    low, high = min(phi.min(), fit.phi.min(initial=np.inf)), max(phi.max(), fit.phi.max(initial=-np.inf))
    pad = max(5, 0.2 * (high - low))
    ax.set_xlim(low - pad, high + pad)
    ax.set_ylim(0, 1.24 * max(amplitude.max(), height.max(initial=0)))
    ax.set_xlabel(r"$\phi$ (rad m$^{-2}$)")
    ax.set_ylabel(r"$|F(\phi)|$")
    ax.tick_params(direction="in", top=True, right=True)
    ax.legend(frameon=False, ncol=2, loc="upper right", handletextpad=0.1, columnspacing=1)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=240)
    print("Saved", output.resolve())
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phi", type=float, nargs="+", help="Depths in rad/m^2 (default -20 30)")
    parser.add_argument("--amp", type=float, nargs="+", help="Amplitudes at the highest frequency")
    parser.add_argument("--phase", type=float, nargs="+", help="Intrinsic Q+iU phases in degrees")
    parser.add_argument("--index", type=float, nargs="+", help="Spectral indices for amplitude proportional to frequency**index")
    parser.add_argument("--freq", type=float, nargs=2, default=[700, 1800], metavar=("LOW", "HIGH"), help="Frequency limits in MHz (default 700 1800)")
    parser.add_argument("--channels", type=int, default=1000, help="Uniform frequency channels (default 1000)")
    parser.add_argument("--noise", type=float, default=0, help="Gaussian standard deviation per Q and U channel")
    parser.add_argument("--seed", type=int, default=42, help="Noise seed (default 42)")
    parser.add_argument("--output", type=Path, default=Path("runs/fdf.png"))
    parser.add_argument("--no-show", action="store_true", help="Save without opening a window")
    parser.add_argument("--no-plot", action="store_true", help="Run without Matplotlib")
    args = parser.parse_args()

    phi = np.array(args.phi if args.phi else [-20., 30.])
    def per_source(values, default, flag):
        a = np.atleast_1d(np.asarray(default if values is None else values, dtype=float))
        if a.size not in (1, phi.size) or not np.isfinite(a).all():
            parser.error(f"{flag} needs one finite value or one per source")
        return np.broadcast_to(a, phi.shape)

    amp = per_source(args.amp, 1 if args.phi else [1, 0.7], "--amp")
    phase = np.deg2rad(per_source(args.phase, 0, "--phase"))
    index = per_source(args.index, 0, "--index")
    low, high = args.freq
    if not (0 < low < high < np.inf) or args.channels < 4:
        parser.error("Use positive increasing MHz limits and at least four channels")
    if not np.isfinite(phi).all() or np.any(amp <= 0):
        parser.error("Use finite depths and positive amplitudes")
    if not 0 <= args.noise < np.inf or args.seed < 0:
        parser.error("Use a finite nonnegative noise level and a nonnegative seed")

    # Descending frequencies give ascending wavelength squared.
    freq = np.linspace(high, low, args.channels)
    x = (299792458.0 / (freq * 1e6)) ** 2
    p = sum(a * (freq / high)**s * np.exp(1j * (b + 2 * d * x))
            for a, s, b, d in zip(amp, index, phase, phi))
    if args.noise:
        rng = np.random.default_rng(args.seed)
        p += args.noise * (rng.normal(size=x.size) + 1j * rng.normal(size=x.size))

    fit = rmmp.estimate(x, p, device="cpu")
    model = fit.predict(x)
    print("Input depths (rad/m^2)", phi)
    print("Retained components", len(fit.phi))
    print("Primary depth at mean native lambda squared (rad/m^2)", fit.primary)
    print("Depth (rad/m^2)   Amplitude at x_min")
    for i in np.argsort(fit.phi):
        print(f"{fit.phi[i]:15.5f}   {abs(fit.coefficient[i]):.5f}")
    print(f"Complex residual RMS {np.sqrt(np.mean(abs(p - model)**2)):.3e}")
    if not args.no_plot:
        plot_fdf(phi, amp, fit, args.output, not args.no_show)


if __name__ == "__main__":
    main()
