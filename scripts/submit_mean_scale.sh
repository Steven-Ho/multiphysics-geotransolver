#!/bin/bash
set -euo pipefail
root=${1:-runs/benchmark_ori/standard_01}
test -f "$root/manifest.json"
mkdir -p logs
out=$(mktemp -d "$root/mean_scale.XXXXXXXX")
echo "Reports: $out"
cpu=()
if [[ -n "${MP_CPU_PARTITION:-}" ]]; then cpu+=(--partition="$MP_CPU_PARTITION"); fi
prep=$(sbatch --parsable --job-name=mean-scale-prep --mem=16G "${cpu[@]}" \
    scripts/benchmark_cpu.sbatch mean-scale-prepare "$root" "$out")
jobs=()
for family in G I; do
    probe=$(sbatch --parsable --job-name="mean-scale-probe-$family" --time=00:45:00 \
        --kill-on-invalid-dep=yes --dependency="afterok:${prep%%;*}" \
        scripts/benchmark.sbatch mean-scale "$root" "$out" "$family" --probe)
    job=$(sbatch --parsable --job-name="mean-scale-fit-$family" --time="${MP_MEAN_SCALE_TIME:-1-00:00:00}" \
        --kill-on-invalid-dep=yes --dependency="afterok:${probe%%;*}" \
        scripts/benchmark.sbatch mean-scale "$root" "$out" "$family")
    jobs+=("${job%%;*}")
    echo "$family probe=$probe training=$job"
done
dep=$(IFS=:; echo "${jobs[*]}")
report=$(sbatch --parsable --job-name=mean-scale-report --kill-on-invalid-dep=yes \
    --dependency="afterok:$dep" "${cpu[@]}" scripts/benchmark_cpu.sbatch mean-scale-report "$root" "$out")
echo "prepare=$prep report=$report"
