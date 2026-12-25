#!/bin/bash
set -euo pipefail
data=${1:?Pass the existing geo_cases directory}
spatial=${2:?Pass the existing geo_spatial directory with checkpoints and references}
response=${3:?Pass the existing geo_pressure_response directory with checkpoints}
root=${4:-runs/benchmark_ori/standard_01}
mean=${5:-"$root/g0_full_probe.sjxKXzsH"}
source=${6:-../turbine-surrogate}
test -s "$data/cases.json"
test -s "$spatial/spatial.json"
test -s "$mean/prepared.json"
test -f "$source/tfai/models/_vendor/geotransolver2/__init__.py"
for mode in pod-spatial linear-spatial mean-residual anchor-residual; do
    run=$spatial
    if [[ $mode == *-residual ]]; then run=$response; fi
    for checkpoint in best last; do
        test -s "$run/$mode/structural/$checkpoint.pt"
    done
done
mkdir -p logs
out=$(mktemp -d "$mean/geo_condition.XXXXXXXX")
echo "Output: $out"
if [[ -d "$data/structural/neighbors" ]]; then
    export TURBINE_GEO_CACHE_DIR="$(cd "$data/structural/neighbors" && pwd)"
fi
jobs=()
for mode in pod-spatial linear-spatial mean-residual anchor-residual; do
    run=$spatial
    if [[ $mode == *-residual ]]; then run=$response; fi
    job=$(sbatch --parsable --time=00:25:00 --job-name="swap-$mode" \
        scripts/benchmark.sbatch geo-cases "$root" "$mean" "$run" --data "$data" \
        --source "$source" --physics structural --mode "$mode" --diagnostic "$out/$mode.json")
    jobs+=("${job%%;*}")
    echo "swap-$mode=$job"
done
swaps=$(IFS=:; echo "${jobs[*]}")
for variant in global-token output-pressure; do
    extra=()
    if [[ $variant == output-pressure ]]; then extra+=(--output-pressure); fi
    job=$(sbatch --parsable --time="${MP_GEO_CONDITION_TIME:-02:30:00}" \
        --dependency="afterok:$swaps" --kill-on-invalid-dep=yes --job-name="fit-$variant" \
        scripts/benchmark.sbatch geo-cases "$root" "$mean" "$spatial" --data "$data" \
        --source "$source" --physics structural --mode linear-spatial \
        --epochs "${MP_GEO_CONDITION_EPOCHS:-800}" --fit-pair "$out" \
        --diagnostic "$out/$variant.json" "${extra[@]}")
    jobs+=("${job%%;*}")
    echo "fit-$variant=$job"
done
cpu=()
if [[ -n "${MP_CPU_PARTITION:-}" ]]; then cpu+=(--partition="$MP_CPU_PARTITION"); fi
dep=$(IFS=:; echo "${jobs[*]}")
report=$(sbatch --parsable --job-name=geo-condition-report --time=00:10:00 \
    --dependency="afterok:$dep" --kill-on-invalid-dep=yes "${cpu[@]}" \
    scripts/benchmark_cpu.sbatch geo-condition-report "$out")
echo "report=$report"
echo "Return archive: $out.tar.gz"
