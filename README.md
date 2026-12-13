# RM-MP | Rotation Measure Matrix Pencil

RM-MP estimates continuous Faraday depths from complex polarization spectra
`P = Q + iU`. This repository contains the estimator, synthetic experiments
and comparisons with RM-MUSIC, RM-CLEAN and CRAFT.

Start with [example.py](example.py) to fit one spectrum using RM-MP alone.
It runs on CPU with NumPy and PyTorch, with Matplotlib for plotting. All input data are generated locally.
For your own spectrum, see [Using the estimator](#using-the-estimator).

## CPU quick start

Open a terminal in the repository root, where `run.py` is located. Use 64-bit
Python 3.11 or 3.12. Create and activate a virtual environment.

**Linux (bash)**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Standalone RM-MP example

```bash
python -m pip install numpy==1.26.4 matplotlib==3.10.0 -r requirements-torch.txt
python example.py
```

The script generates one noiseless spectrum, estimates the number of modes
and reconstructs the complex polarization on the original channels. It prints
the fitted depths, amplitudes and residual RMS. It saves and displays a discrete Faraday dispersion function (FDF) in `runs/fdf.png`. Open circles indicate the input components. Black dots indicate the RM-MP estimates. Stems show the discrete weights at the highest frequency without beam smoothing.

#### Customize the synthetic spectrum

```bash
python example.py --phi -40 0 55 --amp 1 0.6 0.8 --freq 800 1700 --channels 512 --noise 0.01 --output runs/custom.png
python example.py --phi -15 25 --amp 1 0.8 --phase 0 90 --index -0.7 -0.5 --output runs/spectrum.pdf
python example.py --help
```

| Option | Meaning | Default |
|---|---|---|
| `--phi` | One Faraday depth per source in rad/m² | -20 30 |
| `--amp` | Positive amplitude at the upper frequency limit | 1 and 0.7 for the default pair, 1 per source with explicit depths |
| `--freq` | Lower and upper frequencies in MHz | 700 1800 |
| `--channels` | Number of uniformly spaced channel centers including both limits | 1000 |
| `--index` | Spectral index s in A(ν) = A(high) × (ν/high)^s | 0 |
| `--phase` | Intrinsic phase of Q+iU in degrees, twice the polarization angle | 0 |
| `--noise` | Independent Gaussian noise standard deviation in each of Q and U | 0 |
| `--seed` | Random seed for reproducible noise | 42 |

Supply one amplitude, phase or index to apply it to all components, or one value per depth in matching order. Input depths determine the simulated sources only. The estimator uses its own selection rules, including the default ±200 rad/m² search interval and eight-mode cap. Nonzero spectral indices change the simulated amplitude law and can affect recovery.

Use `python example.py --no-show` on a server, `python example.py --output runs/fdf.pdf` for a vector figure, or `python example.py --no-plot` to skip Matplotlib.
No comparison methods or external data are needed.

| Input depth (rad/m^2) | Expected fitted depth (approx.) | Amplitude (approx.) |
|---:|---:|---:|
| -20 | -20 | 1.0 |
| 30 | 30 | 0.7 |

## Using the estimator

Only NumPy and PyTorch are needed to import [the RM-MP estimator](algorithms/rmmp.py).
The experiment runners also import all baseline dependencies. Run this Python
example from the repository root.

```python
import numpy as np
from algorithms import rmmp

frequency_hz = np.linspace(1.8e9, 0.7e9, 1000)
x = (299792458.0 / frequency_hz) ** 2
p = np.exp(2j * (-20.0) * x) + 0.7 * np.exp(2j * 30.0 * x)

fit = rmmp.estimate(x, p, device="cpu")
print("Faraday depths (rad/m^2)", np.sort(fit.phi))
print("Subspace dimension", fit.order)
print("Retained modes", len(fit.phi))
model = fit.predict(x)
```

For measured data, set `p = Q + 1j * U`. Remove invalid channels and supply
strictly increasing, distinct wavelength-squared coordinates in m². Apply
the same permutation to the spectrum when sorting. A batch of shape
`(batch_size, channels)` must share one coordinate array and returns a list
of fits. A single spectrum returns one `Fit`.

- `phi` contains the retained Faraday depths in rad/m². The array can be empty.
- `alpha` gives the real exponential rates in m⁻².
- `coefficient` contains jointly fitted complex amplitudes at `fit.reference`,
  the smallest wavelength-squared coordinate.
- `fit.primary` returns the depth of the retained mode with the largest
  amplitude at `fit.native_mean`, the arithmetic mean of the valid input
  wavelength-squared coordinates before interpolation. It returns NaN for
  an empty fit. Remove flagged channels before calling the estimator.
- `fit.mean_amplitude` gives the values used for ranking,
  `abs(fit.coefficient) * exp(fit.alpha * (fit.native_mean - fit.reference))`.
  The example plot and archived coefficient magnitudes still refer to the
  smallest wavelength squared.
- `order` is the dimension before candidate filtering. Use `len(fit.phi)`
  for the number of retained components.

RM-MP interpolates to uniform wavelength squared, forms a Hankel matrix
and estimates poles by subspace shift invariance. By default the simulations
use 1,000 grid points, a window of 333 samples outside B3, at most eight modes
and a relative singular-value threshold of 1e-5. Candidates must satisfy
|α| ≤ 10 m⁻² and the intersection of the alias-free interval with ±200 rad/m².
Amplitudes are evaluated at the mean valid native wavelength squared. Modes
below 10% of the strongest eligible amplitude are removed without refitting.
See [settings.py](algorithms/settings.py) for the estimator defaults.

## Running experiments

For the simulation suite, install the additional dependencies and run the window scan with one spectrum per setting.

```bash
python -m pip install -r requirements-torch.txt -r requirements.txt
python -m pip check
python run.py smoke runs/smoke --device cpu
```

A successful run creates 19 data rows in `runs/smoke/timing.csv` and reports
`"status": "complete"` for B3 in `runs/smoke/elapsed.json`. The smoke test
checks execution and output structure. Use the full window scan for statistics.

**Choose a new output directory for every command.** Both entry points refuse
to overwrite an existing directory. The parent directory may already exist.
There is no automatic resume. All paths below are relative to the repository root.

[run.py](run.py) runs stages sequentially and writes aggregate timings.
It defaults to CUDA. The examples below explicitly select the CPU.

| Command | Scope | Expected trial rows |
|---|---|---:|
| `python run.py smoke runs/smoke2 --device cpu` | B3, one realization per window | 19 |
| `python run.py window runs/window --device cpu` | B3, 100 realizations per window | 1,900 |
| `python run.py rest runs/rest --device cpu` | All stages except B3 | 27,400 |
| `python run.py full runs/full --device cpu` | B3, B1, B2, R1 through R5 | 29,300 |

The full suite includes 129 simulation conditions and 293 condition–method
pairs. Each pair has five repeats of 20 spectra. A trial row records one
method on one spectrum. Methods within a condition share the observations.
Allow several hours and a few GB of free disk space for a full run.

| Stage | Conditions | Experiment | Methods |
|---|---:|---|---|
| B1 | 45 | Pair separation from 0.1 to 1.5 W at 15, 20 and 25 dB | RM-MP, RM-CLEAN, CRAFT |
| B2 | 9 | Resolved pair at 1.5 W, SNR from 0 to 40 dB | RM-MP, RM-CLEAN, CRAFT |
| B3 | 19 | Hankel window L/N from 0.05 to 0.95 in steps of 0.05 | RM-MP |
| R1 | 36 | Pair separation, amplitude ratio and relative phase | RM-MP, RM-MUSIC |
| R2 | 8 | Single component at two positions and four SNRs | RM-MP, RM-MUSIC |
| R3 | 4 | Sampling grid, random channel loss and a contiguous gap | RM-MP, RM-MUSIC |
| R4 | 6 | Grid refinement at 20 and 40 dB | RM-CLEAN, CRAFT |
| R5_alpha | 1 | Single component with exponential amplitude decay | RM-MP, RM-MUSIC |
| R5_slab | 1 | Faraday slab | RM-MP, RM-CLEAN |

W is the nominal RMSF width, 2√3 divided by the wavelength-squared span.
The standard setup samples 0.7–1.8 GHz in 1,000 channels. B3 uses an
equal-amplitude, equal-phase pair separated by 0.5 W at 20 dB, sharing
noise realizations across window settings. The base random seed is 42.
The suite covers synthetic data only. Survey processing and a separate
fixed-order study are outside this repository.

### Select a condition or replay saved observations

[experiments.py](experiments.py) provides finer control. It defaults to CPU
and a batch size of eight. Specify five to match the stage runner.
Use explicit stages for custom runs. With no selection, simulation omits
R4 and the slab case. An explicit `--methods` list overrides each case's methods.

```bash
python experiments.py --list
python experiments.py --simulate --case B1_snr20_sep0.5 --methods RM-MP RM-MUSIC RM-CLEAN CRAFT --repeats 1 --trials 1 --device cpu --output runs/example
python experiments.py --replay runs/example --methods RM-MP --device cpu --output runs/replay
```

To run only RM-MUSIC on the decaying component, use the command below.
RM-MUSIC estimates depth without fitting the decay rate. For older archives,
pass `--methods RM-MP RM-MUSIC` during replay to override the saved method list.

```bash
python experiments.py --simulate --case R5_alpha --methods RM-MUSIC --batch-size 5 --device cpu --output runs/alpha-music
```

For all RM-MP conditions including B3, run the following command. R4 only
tests grid-based methods. This command produces 12,300 rows.

```bash
python experiments.py --simulate --stages B1,B2,B3,R1,R2,R3,R5 --methods RM-MP --batch-size 5 --device cpu --output runs/mp
```

For a paired CPU comparison after a full GPU run, use the saved spectra.
Keep the JSON metadata next to each NPZ file.

```bash
python experiments.py --replay runs/full-gpu --stages B1,B2,B3,R1,R2,R3,R5 --methods RM-MP --batch-size 5 --device cpu --output runs/mp-replay
```

### CUDA

Use a separate environment with a CUDA-enabled PyTorch build compatible
with the NVIDIA driver. Install the remaining dependencies and check that
PyTorch sees the GPU before launching the suite.

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()"
python run.py full runs/full-gpu --device cuda
```

The reference server used an RTX 3090, Python 3.12.13 and PyTorch
2.12.1+cu130. The quick-start PyTorch pin is separate from that environment.
RM-MP uses double-precision Gram decomposition on CPU and single-precision
direct SVD on CUDA. RM-MUSIC uses double precision. RM-CLEAN and CRAFT
run on CPU even when CUDA is selected. Record device and precision when
reporting timings. Numerical results may vary across implementations.

## Reading results

The stage runner creates one subdirectory per stage. Direct calls to
`experiments.py` write the stage files directly into the requested directory.

| File | Contents |
|---|---|
| `elapsed.json` | Stage status and wall time including startup, simulation, scoring and file writes |
| `timing.csv` | Total fit seconds and amortized milliseconds per spectrum for each condition and method |
| `<stage>/run.json` | Arguments, settings, source hashes, device and package versions |
| `<stage>/trials.csv` | Per-trial scores, candidate counts and batch-averaged timing |
| `<stage>/summary.csv` | Recovery rates, Wilson intervals, conditional RMSE and mean fit time |
| `<stage>/*_repeat*.npz` | Input coordinates, noisy spectra, truth and method outputs |
| `<stage>/*_repeat*.json` | Condition and repeat metadata required for replay |

Only `run.py` writes the first two files. It sets the OpenMP, OpenBLAS and
MKL thread limits to one and uses batches of five. On CUDA simulations it
warms up RM-MP and synchronizes the device around each timed method call.
Fit times include transfers and exclude scoring and archive writes.
The first call to other methods can include initialization.

Position recovery requires matching each true depth within the prescribed
tolerance. B1, B2, B3 and R4 use the two strongest in-range candidates for
position scoring. Complete recovery requires matching the full truth with
no extra candidates. Conditional RMSE uses successful position matches only.
Consult `evaluate` and `summary` in [experiments.py](experiments.py) for
the stage-specific definitions and treatment of extended emission.

## Troubleshooting

- **Output directory exists** — choose another path, including after an interrupted run.
- **CUDA unavailable** — use `--device cpu` or check the active PyTorch installation.
- **Missing RMutils or pkg_resources** — install `requirements.txt` in the same
  interpreter that runs the scripts. RM-Tools imports these modules at startup.
- **Large output directories** — keep generated files under `runs/` to keep them
  out of Git. Preserve both archive files when moving a repeat.

## Third-party software

RM-CLEAN calls [RM-Tools](https://github.com/CIRADA-Tools/RM-Tools).
The [CRAFT](https://github.com/suchethac/craft) implementation is bundled under
its [upstream license](algorithms/_vendor/CRAFT_LICENSE).
[Source records](algorithms/_vendor/SOURCES.json) include the upstream commits
and checksums. The baseline implementations remain credited to their authors.
