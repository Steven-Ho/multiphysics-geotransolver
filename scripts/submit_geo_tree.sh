#!/bin/bash
# Launch independent continuations of the standard ORI benchmark.
set -euo pipefail
root=${1:-runs/benchmark_ori/standard_01}
if [[ ! -f "$root/manifest.json" || ! -f "$root/prepared/ORI_case007.npz" ]]; then
    echo "Expected the original Standard benchmark directory with prepared cases: $root" >&2
    exit 2
fi
mkdir -p logs
cpu=(--nodes=1 --mem="${MP_CPU_MEM:-128G}")
if [[ -n "${MP_CPU_PARTITION:-}" ]]; then cpu+=(--partition="$MP_CPU_PARTITION"); fi
for stage in geo400 tree25; do
    job=$(sbatch --parsable --job-name="mp-$stage" --nodes=1 --time="${MP_STAGE_TIME:-24:00:00}" \
        scripts/benchmark.sbatch "$stage" "$root" --pairs "${MP_PAIRS:-1048576}")
    echo "$stage job $job"
    report=$(sbatch --parsable --job-name="report-$stage" --dependency="afterok:${job%%;*}" \
        "${cpu[@]}" scripts/benchmark_cpu.sbatch report "$root" --stage "$stage")
    echo "$stage report $report"
done
