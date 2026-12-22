#!/bin/bash
set -euo pipefail
root=${1:-runs/benchmark_ori/standard_01}
test -f "$root/manifest.json"
mkdir -p logs
out=$(mktemp -d "$root/mean_field.XXXXXXXX")
cpu=()
if [[ -n "${MP_CPU_PARTITION:-}" ]]; then cpu+=(--partition="$MP_CPU_PARTITION"); fi
prep=$(sbatch --parsable --job-name=mean-prep --mem=16G "${cpu[@]}" \
    scripts/benchmark_cpu.sbatch mean-field-prepare "$root" "$out")
job=$(sbatch --parsable --job-name=mean-fit --time=04:00:00 --kill-on-invalid-dep=yes \
    --dependency="afterok:${prep%%;*}" scripts/benchmark.sbatch mean-field "$root" "$out")
report=$(sbatch --parsable --job-name=mean-report --kill-on-invalid-dep=yes \
    --dependency="afterok:${job%%;*}" "${cpu[@]}" \
    scripts/benchmark_cpu.sbatch mean-field-report "$root" "$out")
echo "Reports: $out"
echo "prepare=$prep training=$job report=$report"
