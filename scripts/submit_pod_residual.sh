#!/bin/bash
set -euo pipefail
data=${1:?Pass the existing geo_cases directory containing cases.json}
test -s "$data/cases.json"
mkdir -p logs
out=$(mktemp -d "$data/pod_residual.XXXXXXXX")
partition=()
if [[ -n "${MP_CPU_PARTITION:-}" ]]; then partition+=(--partition="$MP_CPU_PARTITION"); fi
job=$(sbatch --parsable --job-name=ori-pod-residual --cpus-per-task=2 --mem=4G \
    --time=00:30:00 "${partition[@]}" scripts/benchmark_cpu.sbatch pod-residual "$data" "$out")
echo "CPU job: $job"
echo "Return archive: $out.tar.gz"
