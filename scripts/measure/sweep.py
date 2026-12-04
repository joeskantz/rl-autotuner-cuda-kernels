"""Measure every config on a list of shapes and write data/<table>/ (format in DATA_SPEC.md).

Per shape: timing pass (build/sweep), counter pass (ncu on build/sweep --profile, split
into chunks of rows), one re-profile round for rows slowed by other GPU work, then join
timing and counters on the row key. Intermediate files go to build/runs/<table>/;
finished steps are skipped on rerun, so an interrupted run picks up where it left off.

  python3 -m scripts.measure.sweep                          # pilot (3 training shapes)
  python3 -m scripts.measure.sweep --table full             # all 40 shapes (scripts/common/shapes.py)
  python3 -m scripts.measure.sweep --table test --every 200 # quick test on a subset of variants
"""

import argparse
import csv
import datetime
import json
import os
import re
import statistics
import subprocess
from pathlib import Path

from scripts.common.design_space import SPLITK_VALUES, all_variants
from scripts.common.shapes import FULL_SHAPES, PILOT_SHAPES

ROOT = Path(__file__).resolve().parents[2]

# Default shapes per table; any other table name measures the pilot shapes unless --shapes is given
TABLE_SHAPES = {"pilot": PILOT_SHAPES, "full": FULL_SHAPES}

# column -> ncu metric. Chosen from the pilot's data quality (see DATA_SPEC.md).
NCU_METRICS = {
    "ncu_occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "ncu_sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "ncu_smem_bank_conflicts": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
    "ncu_l2_hit_pct": None,  # computed from L2_HIT and L2_MISS below
    "ncu_l1_to_l2_sectors": "lts__t_sectors_srcunit_tex.sum",
    "ncu_stall_long_scoreboard": "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "ncu_duration_us": "gpu__time_duration.sum",  # for checks only, not in the RL state
}
# ncu's own lts__t_sector_hit_rate.pct (hits / sectors) can exceed 100% on this GPU
L2_HIT, L2_MISS = "lts__t_sectors_lookup_hit.sum", "lts__t_sectors_lookup_miss.sum"
METRICS = [m for m in NCU_METRICS.values() if m] + [L2_HIT, L2_MISS]

# One ncu process slows down the longer it runs (0.13 s per row fresh, 0.5 s after ~20k rows),
# so each shape is profiled in chunks of rows, each in a fresh process.
CHUNK_ROWS = 1100
# A profile is re-done if its ncu duration is this much above the usual ratio to ms_median.
SLOW_RATIO = 1.25

KEY = ["M", "N", "K", "BM", "BN", "BK", "TM", "TN", "VEC", "STAGES", "SPLITK", "PAD"]
TIMING = ["ms_median", "ms_mean", "ms_std", "n_reps", "n_tries", "gflops"]
MAX_CV = 0.05  # same as bench/sweep.cu


def sh(*cmd, **kwargs):
    return subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True, text=True, **kwargs)


def out(*cmd):
    return sh(*cmd, capture_output=True).stdout.strip()


def profile(cmd, rows, work, dest, log):
    """Run ncu on the given rows (indices into the timing CSV) and save its results as
    a CSV at dest. The .ncu-rep is deleted: it stores every compiled module the rows touch
    (~30 MB for a chunk of neighboring rows, up to ~320 MB for rows spread over all 64)."""
    rows_file, rep, tmp = work / "tmp.rows", work / "tmp.ncu-rep", work / "tmp.ncu.csv"
    rows_file.write_text("".join(f"{r}\n" for r in rows))
    sh("ncu", "--metrics", ",".join(METRICS), "-k", "regex:sgemm_tiled", "-f", "-o", work / "tmp",
       *cmd, "--profile", "--rows", rows_file, stdout=log, stderr=log)
    with open(tmp, "w") as f:
        sh("ncu", "--import", rep, "--csv", "--page", "raw", "--print-units", "base",
           "--print-kernel-base", "demangled", stdout=f)
    tmp.rename(dest)  # rename when done, so a crash never leaves a "finished" file
    rep.unlink()
    rows_file.unlink()


def read_counters(path, M, N, K):
    """Row key -> {column: value}. The key is rebuilt from the kernel name's
    template args and grid z (SPLITK), so launch order doesn't matter."""
    with open(path) as f:
        rows = list(csv.reader(f))
    col = {name: i for i, name in enumerate(rows[0])}
    counters = {}
    for r in rows[2:]:  # rows[1] is units
        BM, BN, BK, TM, TN, VEC, PAD, STAGES = map(int, re.search(r"<(.*?)>", r[col["Kernel Name"]]).group(1).split(","))
        key = (M, N, K, BM, BN, BK, TM, TN, VEC, STAGES, int(r[col["launch__grid_dim_z"]]), PAD)
        assert key not in counters, f"profiled twice: {key}"
        get = lambda m: float(r[col[m]].replace(",", ""))
        c = {name: get(m) for name, m in NCU_METRICS.items() if m}
        hit, miss = get(L2_HIT), get(L2_MISS)
        c["ncu_l2_hit_pct"] = 100 * hit / (hit + miss)
        c["ncu_duration_us"] /= 1e3  # ns
        counters[key] = c
    return counters


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--table", default="pilot")
    p.add_argument("--shapes", nargs="+", metavar="MxNxK", help="default: the table's shapes")
    p.add_argument("--every", type=int, default=1, help="keep every S-th variant")
    args = p.parse_args()
    args.shapes = args.shapes or [str(s) for s in TABLE_SHAPES.get(args.table, PILOT_SHAPES)]

    os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ["PATH"]  # not set in non-interactive shells
    work, table = ROOT / "build/runs" / args.table, ROOT / "data" / args.table
    work.mkdir(parents=True, exist_ok=True)
    table.mkdir(parents=True, exist_ok=True)
    sh("make", "-s", f"-j{os.cpu_count()}", "build/sweep")
    started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    nrows = len(all_variants()[::args.every]) * len(SPLITK_VALUES)
    quality = {}

    for shape in args.shapes:
        M, N, K = map(int, shape.split("x"))
        name = f"M{M}_N{N}_K{K}"
        cmd = ["build/sweep", M, N, K, "--every", args.every]

        timing_csv = work / f"{name}.timing.csv"
        if not timing_csv.exists():
            print(f"{name}: timing {nrows} rows", flush=True)
            # An ncu run that was interrupted leaves the GPU locked at base clock
            # (~20% slower), so unlock it first
            sh("ncu", "--clock-control", "reset", stdout=subprocess.DEVNULL)
            with open(work / "tmp.csv", "w") as f:
                sh(*cmd, stdout=f)
            (work / "tmp.csv").rename(timing_csv)
        with open(timing_csv) as f:
            timing = list(csv.DictReader(f))
        keys = [tuple(int(r[k]) for k in KEY) for r in timing]

        with open(work / f"{name}.ncu.log", "a") as log:
            counters = {}
            for start in range(0, nrows, CHUNK_ROWS):
                rows = range(start, min(nrows, start + CHUNK_ROWS))
                part = work / f"{name}.ncu{start // CHUNK_ROWS:02d}.csv"
                if not part.exists():
                    print(f"{name}: profiling rows {rows[0]}-{rows[-1]} of {nrows}", flush=True)
                    profile(cmd, rows, work, part, log)
                counters.update(read_counters(part, M, N, K))
            assert len(keys) == len(counters) and set(keys) == set(counters), "timing and ncu rows don't match"

            # Other GPU work sometimes slows a profiled launch, skewing the time-based counters.
            # ncu duration / ms_median is normally steady for each SPLITK (ncu runs at base
            # clocks; ms_median includes zeroing C when SPLITK > 1), so a high ratio flags
            # a slowed profile. Profile those rows once more and keep the faster result
            # (interference only adds time).
            splitk = KEY.index("SPLITK")
            ratio = [counters[k]["ncu_duration_us"] / 1e3 / float(r["ms_median"]) for k, r in zip(keys, timing)]
            usual = {s: statistics.median(x for x, k in zip(ratio, keys) if k[splitk] == s) for s in SPLITK_VALUES}
            slow = [i for i, (x, k) in enumerate(zip(ratio, keys)) if x > SLOW_RATIO * usual[k[splitk]]]
            replaced = 0
            if slow:
                part = work / f"{name}.retry.csv"
                if not part.exists():
                    print(f"{name}: re-profiling {len(slow)} slowed rows", flush=True)
                    profile(cmd, slow, work, part, log)
                for k, c in read_counters(part, M, N, K).items():
                    if c["ncu_duration_us"] < counters[k]["ncu_duration_us"]:
                        counters[k] = c
                        replaced += 1

        with open(table / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(KEY + TIMING + list(NCU_METRICS))
            for r, key in zip(timing, keys):
                w.writerow([r[k] for k in KEY + TIMING] + [f"{counters[key][c]:.6g}" for c in NCU_METRICS])
        quality[name] = {
            "rows_retimed": sum(int(r["n_tries"]) > 1 for r in timing),
            "rows_still_noisy": sum(float(r["ms_std"]) / float(r["ms_mean"]) > MAX_CV for r in timing),
            "rows_reprofiled": len(slow),
            "rows_replaced_by_reprofile": replaced,
        }
        print(f"{name}: wrote {table / name}.csv  {quality[name]}", flush=True)

    gpu, driver = out("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader").split(", ")
    metric_map = dict(NCU_METRICS, ncu_l2_hit_pct=f"100 * {L2_HIT} / ({L2_HIT} + {L2_MISS})")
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
        "timing": "GPU clocks reset (ncu --clock-control reset), then 2 s GPU warmup; "
                  "per row 3 warmup + 10 timed launches, L2 flushed (2x L2 memset) "
                  f"before each timed one; re-timed (up to 3 tries, last kept) if std/mean > {MAX_CV}",
        "ncu_settings": f"defaults (--cache-control all, --clock-control base); fresh process per {CHUNK_ROWS} rows; "
                        f"rows with ncu duration / ms_median > {SLOW_RATIO}x the SPLITK median re-profiled once, faster kept",
        "ncu_metrics": metric_map,
        "quality": quality,
    }
    (table / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
