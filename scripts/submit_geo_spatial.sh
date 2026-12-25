#!/bin/bash
set -euo pipefail
data=${1:?Pass the existing geo_cases directory}
root=${2:-runs/benchmark_ori/standard_01}
mean=${3:-"$root/g0_full_probe.sjxKXzsH"}
source=${4:-../turbine-surrogate}
test -s "$data/cases.json"
test -s "$mean/prepared.json"
test -f "$source/tfai/models/_vendor/geotransolver2/__init__.py"
for i in {001..007}; do
    test -s "$data/case${i}-structural.npy"
done
mkdir -p logs
out=$(mktemp -d "$mean/geo_spatial.XXXXXXXX")
echo "Output: $out"
cpu=()
if [[ -n "${MP_CPU_PARTITION:-}" ]]; then cpu+=(--partition="$MP_CPU_PARTITION"); fi
prep=$(sbatch --parsable --job-name=geo-spatial-prep --time=00:30:00 --mem=4G \
    "${cpu[@]}" scripts/benchmark_cpu.sbatch geo-spatial-prep "$data" "$out")
echo "prepare=$prep"
if [[ -d "$data/structural/neighbors" ]]; then
    export TURBINE_GEO_CACHE_DIR="$(cd "$data/structural/neighbors" && pwd)"
fi
jobs=()
for mode in pod-spatial linear-spatial; do
    job=$(sbatch --parsable --nodes=1 --time="${MP_GEO_SPATIAL_TIME:-01:30:00}" \
        --dependency="afterok:${prep%%;*}" --kill-on-invalid-dep=yes --job-name="$mode" \
        scripts/benchmark.sbatch geo-cases "$root" "$mean" "$out" --data "$data" \
        --source "$source" --physics structural --mode "$mode" --epochs "${MP_GEO_SPATIAL_EPOCHS:-400}")
    jobs+=("${job%%;*}")
    echo "$mode=$job"
done
report=$(sbatch --parsable --job-name=geo-spatial-report --time=00:10:00 \
    --dependency="afterok:${jobs[0]}:${jobs[1]}" --kill-on-invalid-dep=yes "${cpu[@]}" \
    scripts/benchmark_cpu.sbatch geo-spatial-report "$out")
echo "report=$report"
echo "Return archive: $out.tar.gz"
