#!/usr/bin/env bash
# Estimates ncu's cost per kernel profile, to size the full counter-collection run.
# Usage, on the GPU machine (takes a few minutes): ./scripts/ncu_cost.sh
#
# For each shape, times ncu profiling 1 and then N launches of sgemm_tiled.
# (t_N - t_1) / (N - 1) is the cost of one profile, excluding ncu startup,
# which is paid once per ncu process.

set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=/usr/local/cuda/bin:$PATH  # ~/.bashrc only adds this in interactive shells

METRICS=(
    sm__warps_active.avg.pct_of_peak_sustained_active                        # occupancy
    dram__throughput.avg.pct_of_peak_sustained_elapsed
    sm__throughput.avg.pct_of_peak_sustained_elapsed
    l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum                       # bank conflicts
    lts__t_sector_hit_rate.pct                                               # L2 hit rate
    smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio # waiting on global loads
    gpu__time_duration.sum
)
N=72        # sgemm_tiled launches per shape in test_sgemm: 3 configs x (1 check + 3 warmup + 20 timed)
ROWS=21984  # estimated table rows per shape: 5,496 valid variants x 4 SPLITK values
LOGS=build/ncu_cost

# run LOG CMD...: run CMD with output to LOG, print elapsed seconds
run() {
    local log=$1 start=$EPOCHREALTIME
    shift
    "$@" > "$log" 2>&1 || { tail -5 "$log" >&2; exit 1; }
    awk "BEGIN { print $EPOCHREALTIME - $start }"
}

# profile SKIP COUNT: time ncu profiling COUNT sgemm_tiled launches after the first SKIP
profile() {
    local log=$LOGS/skip$1_n$2.log got
    run "$log" ncu --metrics "$(IFS=,; echo "${METRICS[*]}")" -k regex:sgemm_tiled \
                   --launch-skip "$1" --launch-count "$2" build/test_sgemm
    got=$(grep -c '==PROF== Profiling' "$log" || true)
    if (( got != $2 )); then
        echo "expected $2 profiles, got $got (log: $log)" >&2
        grep '==ERROR==' "$log" >&2 || true
        exit 1
    fi
}

mkdir -p "$LOGS"
make -s
t0=$(run "$LOGS/no_ncu.log" build/test_sgemm)

printf '%-22s %6s %12s %12s %13s\n' shape passes "ncu startup" "per profile" "est. h/shape"
# skip = the shape's position in test_sgemm's shape list x N
for shape in "72 decode 1x50257x768" "144 prefill 512x768x3072"; do
    read -r skip label <<< "$shape"
    t1=$(profile "$skip" 1)
    tn=$(profile "$skip" "$N")
    passes=$(grep -oE '[0-9]+ pass' "$LOGS/skip${skip}_n$N.log" | sort -u | cut -d' ' -f1 | paste -sd/ -)
    awk -v l="$label" -v p="$passes" -v t0="$t0" -v t1="$t1" -v tn="$tn" -v n="$N" -v r="$ROWS" 'BEGIN {
        per = (tn - t1) / (n - 1)
        printf "%-22s %6s %10.1f s %10.3f s %13.1f\n", l, p, t1 - t0, per, per * r / 3600
    }'
done
echo "Logs: $LOGS/"
