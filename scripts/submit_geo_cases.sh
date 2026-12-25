#!/bin/bash
set -euo pipefail
root=${1:-runs/benchmark_ori/standard_01}
mean=${2:-"$root/g0_full_probe.sjxKXzsH"}
source=${3:-../turbine-surrogate}
test -s "$root/manifest.json"
test -s "$mean/prepared.json"
test -f "$source/tfai/models/_vendor/geotransolver2/__init__.py"
mkdir -p logs
out=${4:-}
if [[ -z "$out" ]]; then out=$(mktemp -d "$mean/geo_cases.XXXXXXXX"); fi
test -d "$out"
cpu=()
if [[ -n "${MP_CPU_PARTITION:-}" ]]; then cpu+=(--partition="$MP_CPU_PARTITION"); fi
dependency=()
if [[ ! -s "$out/cases.json" ]]; then
    prep=$(sbatch --parsable --job-name=geo-cases-prep --mem=16G "${cpu[@]}" \
        scripts/benchmark_cpu.sbatch geo-cases-prepare "$root" "$mean" "$out")
    dependency=(--dependency="afterok:${prep%%;*}")
    echo "prepare=$prep"
fi
jobs=()
for physics in fluid thermal structural; do
    case "$physics" in
        fluid) nodes=${MP_GEO_FLUID_NODES:-2} ;;
        thermal) nodes=${MP_GEO_THERMAL_NODES:-2} ;;
        structural) nodes=${MP_GEO_STRUCT_NODES:-1} ;;
    esac
    unset TURBINE_GEO_CACHE_DIR
    if [[ -n "${MP_GEO_FULL_PROBE_DIR:-}" && -d "$MP_GEO_FULL_PROBE_DIR/$physics/neighbors" ]]; then
        export TURBINE_GEO_CACHE_DIR="$(cd "$MP_GEO_FULL_PROBE_DIR/$physics/neighbors" && pwd)"
    fi
    job=$(sbatch --parsable --nodes="$nodes" --time="${MP_GEO_CASES_TIME:-03:00:00}" \
        --kill-on-invalid-dep=yes --job-name="geo-cases-$physics" "${dependency[@]}" \
        scripts/benchmark.sbatch geo-cases "$root" "$mean" "$out" \
        --source "$source" --physics "$physics" --epochs "${MP_GEO_CASES_EPOCHS:-400}")
    jobs+=("${job%%;*}")
    echo "$physics nodes=$nodes job=$job"
done
dep=$(IFS=:; echo "${jobs[*]}")
report=$(sbatch --parsable --job-name=geo-cases-report --kill-on-invalid-dep=yes \
    --dependency="afterok:$dep" "${cpu[@]}" \
    scripts/benchmark_cpu.sbatch geo-cases-report "$out")
echo "report=$report"
echo "Run directory: $out"
echo "Return archive: $out.tar.gz"
