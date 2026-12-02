"""Measure every config on a list of shapes and write data/<table>/ (format in DATA_SPEC.md).

Per shape: timing pass (build/sweep), counter pass (ncu on build/sweep --profile),
then join the two on the row key. Intermediate files go to build/runs/<table>/;
finished passes are skipped on rerun, so an interrupted run picks up where it left off.

  python3 scripts/sweep.py                          # pilot
  python3 scripts/sweep.py --table test --every 200 # quick test on a subset of variants
"""

import argparse
import csv
import datetime
import io
import json
import os
import re
import subprocess
from pathlib import Path

from design_space import SPLITK_VALUES, all_variants

ROOT = Path(__file__).resolve().parent.parent

# training shapes only, so the test shapes stay unseen until evaluation
PILOT_SHAPES = ["1x4096x1024", "512x4096x1024", "512x1024x4096"]

# tentative until the pilot is in (see DATA_SPEC.md)
NCU_METRICS = {
    "ncu_occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "ncu_dram_pct": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "ncu_sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "ncu_smem_bank_conflicts": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
    "ncu_l2_hit_pct": "lts__t_sector_hit_rate.pct",
    "ncu_stall_long_scoreboard": "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "ncu_duration_us": "gpu__time_duration.sum",
}

KEY = ["M", "N", "K", "BM", "BN", "BK", "TM", "TN", "VEC", "STAGES", "SPLITK", "PAD"]
TIMING = ["ms_mean", "ms_std", "n_reps", "gflops"]


def sh(*cmd, **kwargs):
    return subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True, text=True, **kwargs)


def out(*cmd):
    return sh(*cmd, capture_output=True).stdout.strip()


def read_counters(rep, M, N, K):
    """Row key -> counter values. The key is rebuilt from the kernel name's
    template args and grid z (SPLITK), so launch order doesn't matter."""
    rows = list(csv.reader(io.StringIO(out("ncu", "--import", rep, "--csv", "--page", "raw",
                                           "--print-units", "base", "--print-kernel-base", "demangled"))))
    col = {name: i for i, name in enumerate(rows[0])}
    counters = {}
    for r in rows[2:]:  # rows[1] is units
        BM, BN, BK, TM, TN, VEC, PAD, STAGES = map(int, re.search(r"<(.*?)>", r[col["Kernel Name"]]).group(1).split(","))
        key = (M, N, K, BM, BN, BK, TM, TN, VEC, STAGES, int(r[col["launch__grid_dim_z"]]), PAD)
        assert key not in counters, f"profiled twice: {key}"
        vals = {c: float(r[col[m]]) for c, m in NCU_METRICS.items()}
        vals["ncu_duration_us"] /= 1e3  # ns
        counters[key] = [f"{x:.6g}" for x in vals.values()]
    return counters


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--table", default="pilot")
    p.add_argument("--shapes", nargs="+", default=PILOT_SHAPES, metavar="MxNxK")
    p.add_argument("--every", type=int, default=1, help="keep every S-th variant")
    args = p.parse_args()

    os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ["PATH"]  # not set in non-interactive shells
    work, table = ROOT / "build/runs" / args.table, ROOT / "data" / args.table
    work.mkdir(parents=True, exist_ok=True)
    table.mkdir(parents=True, exist_ok=True)
    sh("make", "-s", f"-j{os.cpu_count()}", "build/sweep")
    started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    rows = len(all_variants()[::args.every]) * len(SPLITK_VALUES)

    for shape in args.shapes:
        M, N, K = map(int, shape.split("x"))
        name = f"M{M}_N{N}_K{K}"
        timing_csv, rep = work / f"{name}.timing.csv", work / f"{name}.ncu-rep"
        cmd = ["build/sweep", M, N, K, "--every", args.every]

        # write to a temp name and rename when done, so a crash never leaves a "finished" file
        if not timing_csv.exists():
            print(f"{name}: timing {rows} rows", flush=True)
            with open(work / "tmp.csv", "w") as f:
                sh(*cmd, stdout=f)
            (work / "tmp.csv").rename(timing_csv)
        if not rep.exists():
            print(f"{name}: profiling, progress in {work / name}.ncu.log", flush=True)
            with open(work / f"{name}.ncu.log", "w") as log:
                sh("ncu", "--metrics", ",".join(NCU_METRICS.values()), "-k", "regex:sgemm_tiled",
                   "-f", "-o", work / "tmp", *cmd, "--profile", stdout=log, stderr=log)
            (work / "tmp.ncu-rep").rename(rep)  # ~370 MB: ncu stores each of the 64 modules once

        with open(timing_csv) as f:
            timing = list(csv.DictReader(f))
        counters = read_counters(rep, M, N, K)
        keys = [tuple(int(r[k]) for k in KEY) for r in timing]
        assert len(keys) == len(counters) and set(keys) == set(counters), "timing and ncu rows don't match"
        with open(table / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(KEY + TIMING + list(NCU_METRICS))
            for r, key in zip(timing, keys):
                w.writerow([r[k] for k in KEY + TIMING] + counters[key])
        print(f"{name}: wrote {table / name}.csv", flush=True)

    gpu, driver = out("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader").split(", ")
    meta = {
        "fake": False,
        "gpu": gpu,
        "driver": driver,
        "cuda": re.search(r"V([\d.]+)", out("nvcc", "--version")).group(1),
        "ncu": re.search(r"Version ([\d.]+)", out("ncu", "--version")).group(1),
        "git_commit": out("git", "rev-parse", "HEAD"),
        "git_dirty": bool(out("git", "status", "--porcelain", "--untracked-files=no")),
        "date": started,
        "shapes": args.shapes,
        "every": args.every,
        "timing": "2 s GPU warmup; per row 3 warmup + 10 timed launches, L2 flushed (2x L2 memset) before each timed one",
        "ncu_settings": "defaults (--cache-control all, --clock-control base), one process per shape",
        "ncu_metrics": NCU_METRICS,
    }
    (table / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
