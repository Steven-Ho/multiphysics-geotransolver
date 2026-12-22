#!/bin/bash
set -euo pipefail
root=${1:-runs/benchmark_ori/standard_01}
test -f "$root/manifest.json"
mkdir -p logs
out=${2:-}
if [[ -z "$out" ]]; then
    out=$(mktemp -d "$root/isla400.XXXXXXXX")
fi
echo "Reports: $out"
job=$(sbatch --parsable --nodes=2 --array="0-7%${MP_ISLA400_PARALLEL:-8}" \
    --time="${MP_ISLA400_TIME:-02:00:00}" --job-name=isla400 \
    scripts/benchmark.sbatch isla-perf "$root" "$out" --formal)
cpu=()
if [[ -n "${MP_CPU_PARTITION:-}" ]]; then cpu+=(--partition="$MP_CPU_PARTITION"); fi
report=$(sbatch --parsable --dependency="afterok:${job%%;*}" --kill-on-invalid-dep=yes \
    --job-name=isla400-report "${cpu[@]}" scripts/benchmark_cpu.sbatch \
    isla-perf-report "$root" "$out" --formal)
echo "training=$job report=$report"
