#!/bin/bash
set -euo pipefail
root=${1:-runs/benchmark_ori/standard_01}
test -f "$root/manifest.json"
test -f "$root/tree25/T4/history.json"
test -f "$root/tree25/T5/history.json"
mkdir -p logs
out=$(mktemp -d "$root/isla_perf.XXXXXXXX")
echo "Reports: $out"
job=$(sbatch --parsable --nodes=2 --array="0-7%${MP_ISLA_PERF_PARALLEL:-8}" \
    --time=01:00:00 --job-name=isla-perf scripts/benchmark.sbatch isla-perf "$root" "$out")
cpu=()
if [[ -n "${MP_CPU_PARTITION:-}" ]]; then cpu+=(--partition="$MP_CPU_PARTITION"); fi
report=$(sbatch --parsable --dependency="afterok:${job%%;*}" --kill-on-invalid-dep=yes \
    --job-name=isla-perf-report "${cpu[@]}" scripts/benchmark_cpu.sbatch isla-perf-report "$root" "$out")
echo "performance=$job report=$report"
