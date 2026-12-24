#!/bin/bash
set -euo pipefail
root=${1:-runs/benchmark_ori/standard_01}
test -f "$root/manifest.json"
mkdir -p logs
out=$(mktemp -d "$root/g0_full_probe.XXXXXXXX")
cpu=()
if [[ -n "${MP_CPU_PARTITION:-}" ]]; then cpu+=(--partition="$MP_CPU_PARTITION"); fi
prep=$(sbatch --parsable --job-name=g0-full-prep --mem=16G "${cpu[@]}" \
    scripts/benchmark_cpu.sbatch g0-full-prep "$root" "$out")
job=$(sbatch --parsable --nodes=1 --time=00:45:00 --job-name=g0-full-probe \
    --kill-on-invalid-dep=yes --dependency="afterok:${prep%%;*}" \
    scripts/benchmark.sbatch g0-full-probe "$root" "$out")
echo "prepare=$prep probe=$job"
echo "Return report: $out/probe.json"
