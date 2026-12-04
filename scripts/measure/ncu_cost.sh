#!/usr/bin/env bash
# Estimates ncu's cost per kernel profile, to size the full counter-collection run.
# Usage, on the GPU machine (takes a few minutes): ./scripts/measure/ncu_cost.sh
#
# For each shape, times ncu profiling 1 and then N launches of sgemm_tiled.
# (t_N - t_1) / (N - 1) is the cost of one profile, excluding ncu startup,
# which is paid once per ncu process.

set -euo pipefail
cd "$(dirname "$0")/../.."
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
echo "Estimating how long ncu takes to collect ${#METRICS[@]} counters for every config of one shape."
echo "Profiling $N sgemm_tiled launches per shape (takes a few minutes)..."
echo
t0=$(run "$LOGS/no_ncu.log" build/test_sgemm)

printf '%-22s %6s %11s %12s %11s\n' shape passes kernel "per profile" "full table"
startups=()
# skip = the shape's position in test_sgemm's shape list x N
for shape in "72 decode 1x50257x768" "144 prefill 512x768x3072"; do
    read -r skip label <<< "$shape"
    t1=$(profile "$skip" 1)
    tn=$(profile "$skip" "$N")
    log=$LOGS/skip${skip}_n$N.log
    passes=$(grep -oE '[0-9]+ pass' "$log" | sort -u | cut -d' ' -f1 | paste -sd/ -)
    # mean kernel duration in ms, as measured by ncu
    kernel=$(awk '/gpu__time_duration.sum/ { v = $3; gsub(",", "", v)
        s += v * ($2 == "ms" ? 1 : $2 == "us" ? 1e-3 : 1e-6); n++ } END { print s / n }' "$log")
    startups+=("$(awk "BEGIN { printf \"%.1f\", $t1 - $t0 }")")
    awk -v l="$label" -v p="$passes" -v k="$kernel" -v t1="$t1" -v tn="$tn" -v n="$N" -v r="$ROWS" 'BEGIN {
        per = (tn - t1) / (n - 1)
        printf "%-22s %6s %8.2f ms %9.0f ms %9.1f h\n", l, p, k, per * 1000, per * r / 3600
    }'
done

cat <<EOF

kernel      = mean runtime of one launch under ncu (clocks locked to base speed)
per profile = ncu time for one launch: fixed overhead + passes x kernel
full table  = per profile x $ROWS configs: ncu time to profile every valid config
              of that shape. A lower bound, since the full sweep includes slower
              configs. Excludes the timing pass and compiling.
ncu startup = $(IFS=/; echo "${startups[*]}") s, paid once per ncu process, not per config
Logs: $LOGS/
EOF
