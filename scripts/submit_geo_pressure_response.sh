#!/bin/bash
set -euo pipefail
data=${1:?Pass the existing geo_cases directory containing cases.json}
root=${2:-runs/benchmark_ori/standard_01}
mean=${3:-"$root/g0_full_probe.sjxKXzsH"}
source=${4:-../turbine-surrogate}
test -s "$data/cases.json"
test -s "$root/manifest.json"
test -s "$mean/prepared.json"
test -f "$source/tfai/models/_vendor/geotransolver2/__init__.py"
mkdir -p logs
out=${5:-}
if [[ -z "$out" ]]; then out=$(mktemp -d "$mean/geo_pressure_response.XXXXXXXX"); fi
test -d "$out"
jobs=()
for mode in mean-residual anchor-residual; do
    for physics in fluid thermal structural; do
        case "$physics" in
            fluid) nodes=${MP_GEO_FLUID_NODES:-2} ;;
            thermal) nodes=${MP_GEO_THERMAL_NODES:-2} ;;
            structural) nodes=${MP_GEO_STRUCT_NODES:-1} ;;
        esac
        export TURBINE_GEO_CACHE_DIR="$(cd "$data" && pwd)/$physics/neighbors"
        job=$(sbatch --parsable --nodes="$nodes" --time="${MP_GEO_CASES_TIME:-03:00:00}" \
            --job-name="geo-$mode-$physics" scripts/benchmark.sbatch geo-cases \
            "$root" "$mean" "$out" --data "$data" --source "$source" \
            --physics "$physics" --mode "$mode" --epochs "${MP_GEO_CASES_EPOCHS:-400}")
        jobs+=("${job%%;*}")
        echo "$mode $physics nodes=$nodes job=$job"
    done
done
cpu=()
if [[ -n "${MP_CPU_PARTITION:-}" ]]; then cpu+=(--partition="$MP_CPU_PARTITION"); fi
dep=$(IFS=:; echo "${jobs[*]}")
report=$(sbatch --parsable --job-name=geo-pressure-report --kill-on-invalid-dep=yes \
    --dependency="afterok:$dep" "${cpu[@]}" \
    scripts/benchmark_cpu.sbatch geo-pressure-report "$out" "$data")
echo "report=$report"
echo "Return archive: $out.tar.gz"
