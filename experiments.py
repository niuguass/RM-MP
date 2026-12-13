"""Simulation, replay, and scoring."""
import argparse
import csv
import json
import time
from itertools import chain
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from algorithms import craft, music, rmclean, rmmp
from algorithms.common import refine_peaks, write_csv
from algorithms.settings import SIMULATION, CRAFT_DEFAULTS, CLEAN_DEFAULTS, PACKAGE_VERSION, craft_grid
from run_settings import effective_settings, source_hashes, source_fingerprint

SIMULATION_PHI_RANGE = SIMULATION["phi_range"]
SIMULATION_PROTOCOL = "common-range-local-phase-svd-clean3sigma-nominalbeam-grid6001-craft8192-1000-rms"
SCORING_PROTOCOL = "maximum-cardinality-minimum-distance"

METHODS = ["RM-MP", "RM-MUSIC", "RM-CLEAN", "CRAFT"]


def cases():
    result = []
    def add(stage, name, **settings):
        cell = dict(stage=stage, id=stage + "_" + name, snr=20.0, separation=.5,
                    ratio=1.0, phase=0.0, model="thin", positions=None,
                    sampling="uniform_frequency", mask="none", grid_factor=1,
                    hankel_fraction=SIMULATION["hankel_fraction"],
                    methods=["RM-MP", "RM-CLEAN", "CRAFT"], tolerance="resolution")
        cell.update(settings)
        result.append(cell)
    for snr in (15, 20, 25):
        for sep in np.arange(1, 16) / 10:
            add("B1", f"snr{snr}_sep{sep:g}", snr=snr, separation=float(sep))
    for snr in range(0, 41, 5):
        add("B2", f"snr{snr}", snr=snr, separation=1.5, tolerance="snr")
    for sep in (.3, .5, .8, 1.):
        for ratio in (1., .5, .2):
            for phase in (0., .5, 1.):
                add("R1", f"sep{sep:g}_a{ratio:g}_phase{phase:g}pi", separation=sep,
                    ratio=ratio, phase=phase * np.pi, methods=["RM-MP", "RM-MUSIC"])
    for position in (-.25, .25):
        for snr in (5, 10, 20, 30):
            add("R2", f"phi{position:g}_snr{snr}", snr=snr, positions=[position],
                methods=["RM-MP", "RM-MUSIC"], tolerance="snr")
    for name, sampling, mask in [("ideal_lambda2", "uniform_lambda2", "none"),
                                 ("frequency", "uniform_frequency", "none"),
                                 ("random10", "uniform_frequency", "random10"),
                                 ("gap10", "uniform_frequency", "gap10")]:
        add("R3", name, ratio=.5, phase=np.pi / 2, sampling=sampling, mask=mask,
            methods=["RM-MP", "RM-MUSIC"])
    for snr in (20, 40):
        for factor in (1, 2, 4):
            add("R4", f"snr{snr}_refine{factor}", snr=snr, separation=1.5, grid_factor=factor,
                methods=["RM-CLEAN", "CRAFT"], tolerance="snr")
    for model in ("alpha", "slab"):
        add("R5", model, model=model, positions=[-.25],
            methods=["RM-MP", "RM-CLEAN"], tolerance="snr")
    for fraction in np.arange(1, 20) / 20:
        add("B3", f"L{fraction:g}", hankel_fraction=float(fraction), methods=["RM-MP"])
    return result


def observations(cell, repeat=0, *, trials=20, repeats=5, channels=1000, seed_base=42):
    """Generate the shared native observations."""
    frequency = np.linspace(.7e9, 1.8e9, channels)
    x = (299792458.0 / frequency) ** 2
    if cell["sampling"] == "uniform_lambda2":
        x = np.linspace(x[0], x[-1], channels)
    width = 2 * np.sqrt(3) / np.ptp(x)
    offsets = cell["positions"] if cell["positions"] is not None else [-cell["separation"] / 2, cell["separation"] / 2]
    truth = np.asarray(offsets) * width
    whole_batch = cell["stage"] in ("B2", "B3", "R4")
    seed = seed_base + (0 if whole_batch else repeat)
    size = repeats * trials if whole_batch else trials
    start = repeat * trials if whole_batch else 0
    torch.manual_seed(seed)
    native = torch.tensor(x, dtype=torch.float64)
    sigma = 10 ** (-cell["snr"] / 20)
    if len(truth) == 2 and cell["ratio"] == 1 and cell["phase"] == 0 and cell["model"] == "thin":
        clean = torch.exp(2j * truth[0] * native) + torch.exp(2j * truth[1] * native)
    else:
        if cell["model"] == "slab":
            clean = torch.sinc((.5 * width * native) / np.pi) * torch.exp(2j * truth[0] * native)
        else:
            amplitude = np.ones(len(truth), dtype=complex)
            if len(truth) > 1:
                amplitude[1] = cell["ratio"] * np.exp(1j * cell["phase"])
            clean = sum(complex(a) * torch.exp(2j * float(p) * native) for a, p in zip(amplitude, truth))
            if cell["model"] == "alpha":
                clean *= torch.exp(-4 * native)
    clean = clean.unsqueeze(0).expand(size, -1)
    noisy = clean + (torch.randn_like(clean) + 1j * torch.randn_like(clean)) * sigma
    values = noisy.numpy()[start:start + trials, ::-1].copy()
    x = x[::-1].copy()
    result = []
    for i, y in enumerate(values):
        rng = np.random.default_rng(np.random.SeedSequence([seed, i, 719]))
        keep = np.ones(channels, dtype=bool)
        if cell["mask"] == "random10":
            keep[rng.choice(channels, channels // 10, replace=False)] = False
        if cell["mask"] == "gap10":
            first = int(rng.integers(1, channels - channels // 10))
            keep[first:first + channels // 10] = False
        result.append(dict(x=x[keep], y=y[keep], phi=truth, fwhm=width, sigma=sigma))
    return result


def fit_method(method, batch, cell, device="cpu", *, order=None, craft_iterations=CRAFT_DEFAULTS["max_iter"]):
    if method == "RM-MP":
        groups = {}
        for i, observation in enumerate(batch):
            groups.setdefault(observation["x"].tobytes(), []).append(i)
        results = [None] * len(batch)
        for indices in groups.values():
            x = batch[indices[0]]["x"]
            fits = rmmp.estimate(x, np.stack([batch[i]["y"] for i in indices]), n_samples=SIMULATION["n_samples"],
                window=int(SIMULATION["n_samples"] * cell["hankel_fraction"]), phi_range=SIMULATION_PHI_RANGE,
                order=order, device=device)
            for i, fit in zip(indices, fits):
                results[i] = fit
        return results
    results = []
    for observation in batch:
        x, y = observation["x"], observation["y"]
        factor = cell["grid_factor"]
        if method == "RM-MUSIC":
            fit = music.estimate(x, y, n_samples=SIMULATION["n_samples"], phi_range=SIMULATION_PHI_RANGE,
                                 order=order, device=device)
        elif method == "RM-CLEAN":
            fit = rmclean.estimate(x, y, phi_range=SIMULATION_PHI_RANGE, grid_points=(CLEAN_DEFAULTS["grid_points"] - 1) * factor + 1,
                                  noise_std_fdf=observation["sigma"] / np.sqrt(len(x)))
        elif method == "CRAFT":
            fit = craft.estimate(x, y, phi_max=SIMULATION_PHI_RANGE[1], **craft_grid(factor),
                                 minimum_peak_separation=CRAFT_DEFAULTS["minimum_peak_separation"],
                                 max_iter=craft_iterations)
        else:
            raise ValueError(f"Unknown method: {method}")
        results.append(fit)
    return results


def matches(truth, estimates, tolerance):
    """Maximize match count, then minimize distance."""
    truth, estimates = np.asarray(truth), np.asarray(estimates)
    if not len(truth) or not len(estimates) or tolerance <= 0:
        return []
    if not np.isfinite(tolerance):
        raise ValueError("Matching tolerance must be finite.")
    distance = abs(truth[:, None] - estimates[None, :])
    valid = np.isfinite(distance) & (distance < tolerance)
    # An unmatched truth costs more than all accepted matches combined.
    penalty = len(truth) + 1.0
    cost = np.full((len(truth), len(estimates) + len(truth)), penalty)
    cost[:, :len(estimates)] = np.where(valid, distance / tolerance, 2 * penalty)
    rows, columns = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(rows, columns) if j < len(estimates) and valid[i, j]]


def evaluate(observation, result, cell):
    truth, phi = observation["phi"], result.phi
    amplitude = abs(result.coefficient) if isinstance(result, rmmp.Fit) else result.amplitude
    if isinstance(result, rmmp.Fit):
        amplitude *= np.exp(result.alpha * (observation["x"].mean() - result.reference))
    tolerance = (.2 * observation["fwhm"] if cell["tolerance"] == "snr"
                 else min(.5 * observation["fwhm"], np.ptp(truth) / 2.5))
    selected = phi
    if cell["stage"] in ("B1", "B2", "B3", "R4"):
        common = np.flatnonzero((phi >= SIMULATION_PHI_RANGE[0]) & (phi <= SIMULATION_PHI_RANGE[1]))
        selected = phi[common[np.argsort(amplitude[common])[::-1][:2]]]
    pairs = matches(truth, selected, tolerance)
    all_pairs = matches(truth, phi, tolerance)
    success = len(pairs) == len(truth)
    error = np.mean([(selected[j] - truth[i]) ** 2 for i, j in pairs]) if success else np.nan
    row = dict(search_phi_min=SIMULATION_PHI_RANGE[0], search_phi_max=SIMULATION_PHI_RANGE[1],
               retained_count=len(phi), selected_order=result.order, position_match=int(success),
               conditional_squared_error=error, all_candidate_match=int(len(all_pairs) == len(truth)),
               exact_recovery=int(len(all_pairs) == len(truth) and len(phi) == len(truth)),
               count_match=int(len(phi) == len(truth)),
               extra_count=len(phi) - len(all_pairs), tolerance=tolerance,
               relative_separation_error=np.nan, alpha_estimate=np.nan,
               refined_position_match=np.nan, refined_squared_error=np.nan)
    if len(all_pairs) == len(truth) == 2:
        positions = np.array([phi[j] for _, j in all_pairs])
        row["relative_separation_error"] = abs(abs(np.diff(positions)[0]) / np.ptp(truth) - 1)
    if isinstance(result, rmmp.Fit) and all_pairs:
        row["alpha_estimate"] = result.alpha[all_pairs[0][1]]
    if not isinstance(result, rmmp.Fit) and result.fit is None:
        refined = refine_peaks(result.grid, result.spectrum, selected)
        refined_pairs = matches(truth, refined, tolerance)
        refined_success = len(refined_pairs) == len(truth)
        row["refined_position_match"] = int(refined_success)
        if refined_success:
            row["refined_squared_error"] = np.mean([(refined[j] - truth[i]) ** 2 for i, j in refined_pairs])
    if cell["model"] == "slab":
        row.update(position_match=np.nan, conditional_squared_error=np.nan,
                   all_candidate_match=np.nan, exact_recovery=np.nan,
                   count_match=np.nan, extra_count=np.nan,
                   refined_position_match=np.nan, refined_squared_error=np.nan, alpha_estimate=np.nan,
                   dominant_offset=phi[np.argmax(amplitude)] - truth[0] if len(phi) else np.nan)
    else:
        row["dominant_offset"] = np.nan
    return row


def summary(rows):
    groups = {}
    identities = set()
    for row in rows:
        if "repeat" in row and "trial" in row:
            identity = (row["case"], row["method"], row["repeat"], row["trial"])
            if identity in identities:
                raise ValueError(f"Repeated trial identity: {identity}")
            identities.add(identity)
        groups.setdefault((row["case"], row["method"]), []).append(row)
    result = []
    for (case, method), values in groups.items():
        n = len(values)
        metadata_keys = ("stage", "snr", "separation", "ratio", "phase", "hankel_fraction", "grid_factor",
                         "position", "model", "sampling", "mask", "search_phi_min", "search_phi_max")
        protocol_keys = ("package_version", "simulation_protocol", "scoring_protocol", "source_sha256")
        for key in (*metadata_keys, *protocol_keys, "tolerance", "iteration_budget", "variant", "budget"):
            first = values[0].get(key)
            if any(not same_setting(first, value.get(key)) for value in values[1:]):
                raise ValueError(f"Inconsistent {key} in {case}/{method}; summarize each protocol/source separately.")
        errors = [v["conditional_squared_error"] for v in values if np.isfinite(v["conditional_squared_error"])]
        finite_events = [v["position_match"] for v in values if np.isfinite(v["position_match"])]
        successes = sum(v == 1 for v in finite_events)
        p, low, high = event_interval(finite_events)
        extra_events = [v["extra_count"] > 0 for v in values if np.isfinite(v["extra_count"])]
        refined_events = [v["refined_position_match"] for v in values if np.isfinite(v["refined_position_match"])]
        refined_successes = sum(v == 1 for v in refined_events)
        refined_errors = [v["refined_squared_error"] for v in values if np.isfinite(v["refined_squared_error"])]
        refined_p, refined_low, refined_high = event_interval(refined_events)
        metadata = {k: values[0][k] for k in metadata_keys}
        protocol = {k: values[0].get(k, "") for k in protocol_keys}
        result.append(dict(case=case, method=method, **metadata, **protocol,
            trials=n, valid_trials=len(finite_events), successful=successes,
            position_recovery=p, wilson_low=low, wilson_high=high,
            conditional_rmse=np.sqrt(np.mean(errors)) if errors else np.nan,
            refined_trials=len(refined_events), refined_successful=refined_successes,
            refined_position_recovery=refined_p,
            refined_wilson_low=refined_low, refined_wilson_high=refined_high,
            refined_conditional_rmse=np.sqrt(np.mean(refined_errors)) if refined_errors else np.nan,
            complete_trials=sum(np.isfinite(v["exact_recovery"]) for v in values),
            complete_recovery=finite_mean([v["exact_recovery"] for v in values]),
            count_trials=sum(np.isfinite(v["count_match"]) for v in values),
            count_recovery=finite_mean([v["count_match"] for v in values]),
            extra_trials=len(extra_events),
            extra_detection_fraction=np.mean(extra_events) if extra_events else np.nan,
            mean_extra_count=finite_mean([v["extra_count"] for v in values]),
            mean_seconds=finite_mean([v["seconds_per_spectrum"] for v in values]),
            **{key: finite_median([v[key] for v in values]) for key in
               ("relative_separation_error", "alpha_estimate", "dominant_offset")}))
    return result


def same_setting(left, right):
    if left is None or right is None:
        return left is right
    if isinstance(left, str) or isinstance(right, str):
        return left == right
    return bool(left == right or (np.isnan(left) and np.isnan(right)))


def event_interval(events):
    if not events:
        return np.nan, np.nan, np.nan
    if any(value not in (0, 1) for value in events):
        raise ValueError("Recovery events must be 0, 1 or NaN.")
    n, z = len(events), 1.959963984540054
    p = sum(value == 1 for value in events) / n
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return p, center-half, center+half


def finite_mean(values):
    values = np.asarray(values, dtype=float)
    return np.mean(values[np.isfinite(values)]) if np.isfinite(values).any() else np.nan


def finite_median(values):
    values = np.asarray(values, dtype=float)
    return np.median(values[np.isfinite(values)]) if np.isfinite(values).any() else np.nan


def selected_case(cell, case_ids=None, stages=None, exclude=()):
    return ((not case_ids or cell["id"] in case_ids)
            and (not stages or stages == "all" or cell["stage"] in stages.split(","))
            and cell["id"] not in exclude)


def methods_for(cell, override=None):
    methods = list(override if override is not None else cell.get("actual_methods", cell["methods"]))
    if not methods or len(set(methods)) != len(methods) or any(method not in METHODS for method in methods):
        raise ValueError(f"Require distinct known methods for {cell['id']}: {methods}")
    return methods


def prime_jobs(jobs):
    jobs = iter(jobs)
    first = next(jobs, None)
    if first is None:
        raise ValueError("No selected observations; check input path, cases, stages, exclusions and repeat.")
    return chain((first,), jobs)


def saved_jobs(path, case_ids=None, limit=None, *, stages=None, exclude=(), repeat=None):
    """Read current or legacy observation archives."""
    path = Path(path)
    if not path.exists():
        raise ValueError(f"Replay path does not exist: {path}")
    if limit is not None and limit < 1:
        raise ValueError("Replay limit must be positive.")
    archives = [path] if path.is_file() else sorted(set(path.rglob("*_repeat*.npz")) |
                                                    set(path.rglob("observations_profiles.npz")))
    selected, identities = [], set()
    for archive in archives:
        legacy = archive.name == "observations_profiles.npz"
        metadata = archive.with_name("trials.json") if legacy else archive.with_suffix(".json")
        record = json.loads(metadata.read_text(encoding="utf-8"))
        record = record[0] if legacy else record
        cell = {k: v for k, v in record["case"].items() if k not in ("max_sources", "alpha_max")}
        saved_repeat = record["repeat"]
        if not selected_case(cell, case_ids, stages, exclude) or (repeat is not None and saved_repeat != repeat):
            continue
        if "actual_methods" in record:
            cell["actual_methods"] = record["actual_methods"]
        methods_for(cell)
        identity = (cell["id"], saved_repeat)
        if identity in identities:
            raise ValueError(f"Repeated input case/repeat: {identity}; archive={archive}")
        identities.add(identity)
        selected.append((archive, legacy, record, cell, saved_repeat))
    # Check archive identities before starting a run.
    for archive, legacy, record, cell, saved_repeat in selected:
        with np.load(archive, allow_pickle=False) as data:
            count = sum(k.startswith("x_") for k in data.files)
            count = min(count, limit) if limit is not None else count
            if count < 1:
                raise ValueError(f"Empty observation archive: {archive}")
            batch = [dict(x=data[f"x_{i}"].copy(), y=data[f"y_{i}"].copy(),
                phi=np.asarray(record["truth_phi"]) if legacy else data[f"phi_{i}"].copy(),
                fwhm=record["fwhm"] if legacy else float(data[f"fwhm_{i}"]),
                sigma=10 ** (-cell["snr"] / 20) if legacy else float(data[f"sigma_{i}"])) for i in range(count)]
        yield cell, saved_repeat, batch


def trial_provenance():
    return dict(package_version=PACKAGE_VERSION, simulation_protocol=SIMULATION_PROTOCOL,
                scoring_protocol=SCORING_PROTOCOL, source_sha256=source_fingerprint())


def save_archive(output, cell, repeat, arrays, methods, fit_settings=None):
    archive = output / f"{cell['id']}_repeat{repeat:02d}.npz"
    metadata = archive.with_suffix(".json")
    if archive.exists() or metadata.exists():
        raise FileExistsError(f"Refusing to overwrite archive or metadata: {archive}")
    record = dict(case={k:v for k,v in cell.items() if k != "actual_methods"}, repeat=repeat,
                  actual_methods=list(methods), simulation_protocol=SIMULATION_PROTOCOL,
                  scoring_protocol=SCORING_PROTOCOL, simulation_phi_range=SIMULATION_PHI_RANGE,
                  effective_settings=effective_settings(), fit_settings=fit_settings or {})
    with archive.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    with metadata.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)


def run_job(cell, repeat, batch, methods, output, *, device="cpu", batch_size=8):
    methods = methods_for(cell, methods)
    if not batch:
        raise ValueError("Cannot fit an empty observation batch.")
    provenance = trial_provenance()
    arrays = {f"{key}_{i}": o[key] for i, o in enumerate(batch)
              for key in ("x", "y", "phi", "fwhm", "sigma")}
    rows = []
    fit_settings = {}
    for method in methods:
        for start in range(0, len(batch), batch_size):
            part = batch[start:start + batch_size]
            if device == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            fits = fit_method(method, part, cell, device)
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - started) / len(part)
            for i, (obs, fit) in enumerate(zip(part, fits), start):
                rows.append(dict(case=cell["id"], stage=cell["stage"], method=method, repeat=repeat,
                    trial=i, snr=cell["snr"], separation=cell["separation"], ratio=cell["ratio"],
                    phase=cell["phase"], hankel_fraction=cell["hankel_fraction"], grid_factor=cell["grid_factor"],
                    position=cell["positions"][0] if cell["positions"] else np.nan,
                    model=cell["model"], sampling=cell["sampling"], mask=cell["mask"],
                    iterations=0 if isinstance(fit, rmmp.Fit) else fit.iterations,
                    iteration_budget=CRAFT_DEFAULTS["max_iter"] if method == "CRAFT" else np.nan,
                    cap_reached=int(fit.iterations >= CRAFT_DEFAULTS["max_iter"]) if method == "CRAFT" else np.nan,
                    seconds_per_spectrum=elapsed, **provenance, **evaluate(obs, fit, cell)))
                prefix = f"{method}_{i}_"
                arrays[prefix + "phi"] = fit.phi
                arrays[prefix + "amplitude"] = abs(fit.coefficient) if isinstance(fit, rmmp.Fit) else fit.amplitude
                native = fit if isinstance(fit, rmmp.Fit) else fit.fit
                if native is not None:
                    for key in ("coefficient", "alpha", "reference"):
                        arrays[prefix + key] = getattr(native, key)
                if not isinstance(fit, rmmp.Fit):
                    arrays[prefix + "grid"], arrays[prefix + "profile"] = fit.grid, fit.spectrum
                    if fit.settings is not None:
                        fit_settings[f"{method}_{i}"] = fit.settings
        print(f"{cell['id']} repeat={repeat} {method}: {len(batch)} spectra", flush=True)
    save_archive(output, cell, repeat, arrays, methods, fit_settings)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--simulate", action="store_true")
    source.add_argument("--replay", type=Path)
    parser.add_argument("--list", action="store_true", help="Print the experiment conditions")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--case", nargs="+", help="Select case IDs from --list")
    parser.add_argument("--exclude", nargs="+", default=[])
    parser.add_argument("--stages", help="Comma-separated stages or all; replay defaults to no stage filter")
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--trials", type=int, default=20, help="Trials per repeat")
    parser.add_argument("--limit", type=int, help="Observations per replay archive")
    parser.add_argument("--repeat", type=int, help="Select one saved repeat")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.list:
        for cell in cases():
            print(cell["id"], ",".join(cell["methods"]))
        return
    if not (args.simulate or args.replay) or args.output is None:
        parser.error("Choose --simulate or --replay, and supply --output.")
    if min(args.repeats, args.trials, args.batch_size) < 1:
        parser.error("Counts and batch size must be positive.")
    if args.repeat is not None and args.repeat < 0:
        parser.error("Repeat must be nonnegative.")
    if args.methods is not None:
        methods_for({"id": "selected methods"}, args.methods)
    torch.set_num_threads(1)
    if args.replay:
        jobs = saved_jobs(args.replay, args.case, args.limit, stages=args.stages, exclude=args.exclude, repeat=args.repeat)
    else:
        stages = args.stages if args.stages is not None or args.case else "B1,B2,B3,R1,R2,R3,R5"
        excluded = args.exclude + (["R5_slab"] if args.case is None and args.stages is None else [])
        selected = [c for c in cases() if selected_case(c, args.case, stages, excluded)]
        jobs = ((c, r, observations(c, r, trials=args.trials, repeats=args.repeats))
                for c in selected for r in range(args.repeats) if args.repeat is None or r == args.repeat)
    try:
        jobs = prime_jobs(jobs)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.mkdir(parents=True, exist_ok=False)
    from importlib.metadata import version
    provenance = dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        simulation_protocol=SIMULATION_PROTOCOL, scoring_protocol=SCORING_PROTOCOL, simulation_phi_range=SIMULATION_PHI_RANGE,
        effective_settings=effective_settings(), source_sha256=source_hashes(),
        versions={p: version(p) for p in
        ("numpy", "scipy", "torch", "matplotlib", "astropy", "RM-Tools")},
        cuda=torch.version.cuda, device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu")
    (args.output / "run.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    if args.device == "cuda" and not args.replay:
        warm = next(c for c in cases() if c["stage"] == "B3")
        fit_method("RM-MP", observations(warm, trials=args.batch_size, repeats=1), warm, args.device)
        torch.cuda.synchronize()
    all_rows = []
    with (args.output / "trials.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = None
        for cell, repeat, batch in jobs:
            rows = run_job(cell, repeat, batch, args.methods, args.output,
                           device=args.device, batch_size=args.batch_size)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            all_rows.extend(rows)
    write_csv(args.output / "summary.csv", summary(all_rows))


if __name__ == "__main__":
    main()
