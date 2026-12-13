"""Run independent simulation stages with synchronized fit and wall timings."""
import argparse, csv, json, os, subprocess, sys, time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=["smoke", "window", "full", "rest"])
parser.add_argument("output", type=Path)
parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
args = parser.parse_args()
root = args.output.resolve()
root.mkdir(parents=True, exist_ok=False)
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
stages = ["B3", "B1", "B2", "R1", "R2", "R3", "R4", "R5"]
if args.mode in ("window", "smoke"):
    stages = stages[:1]
elif args.mode == "rest":
    stages = stages[1:]
start = time.perf_counter()
wall = {}
with (root/"timing.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["stage","case","method","L_over_N","spectra","fit_seconds","ms_per_spectrum"])
    for stage in stages:
        out = root/stage
        cmd = [sys.executable, "-B", "-u", str(Path(__file__).with_name("experiments.py")),
               "--simulate", "--stages", stage, "--device", args.device, "--output", str(out),
               "--batch-size", "5"]
        if args.mode == "smoke":
            cmd.extend(["--trials","1","--repeats","1"])
        t = time.perf_counter()
        try:
            subprocess.run(cmd, check=True)
            with (out/"summary.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            if stage == "B3" and {round(float(r["hankel_fraction"]), 6) for r in rows} != {i/20 for i in range(1,20)}:
                raise ValueError("Incomplete window scan")
            for r in rows:
                n, sec = int(r["trials"]), float(r["mean_seconds"])
                if n != (1 if args.mode == "smoke" else 100) or not sec > 0:
                    raise ValueError(r)
                writer.writerow([stage,r["case"],r["method"],r["hankel_fraction"] if r["method"]=="RM-MP" else "",n,n*sec,1000*sec])
            stream.flush()
            wall[stage] = dict(seconds=time.perf_counter()-t, status="complete")
        finally:
            wall.setdefault(stage, dict(seconds=time.perf_counter()-t, status="incomplete"))
            (root/"elapsed.json").write_text(json.dumps(dict(mode=args.mode,device=args.device,
                stages=wall,total_seconds=time.perf_counter()-start),indent=2))
