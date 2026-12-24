#!/bin/bash
set -euo pipefail
root=${1:-runs/benchmark_ori/standard_01}
probe=${2:-"$root/g0_full_probe.sjxKXzsH"}
source=${3:-../turbine-surrogate}
test -s "$root/manifest.json"
for file in prepared.json structural-xyz.npy structural-features.npy structural-mean.npy; do
    test -f "$probe/$file"
done
test -f "$source/tfai/models/_vendor/geotransolver2/__init__.py"
mkdir -p logs
out=${4:-}
if [[ -z "$out" ]]; then out=$(mktemp -d "$probe/geo_structural_B.XXXXXXXX"); fi
test -d "$out"
if [[ -z "${TURBINE_GEO_CACHE_DIR:-}" ]]; then
    caches=("$probe"/geo_structural_B_probe.*/neighbors)
    if [[ ${#caches[@]} == 1 && -d "${caches[0]}" ]]; then
        export TURBINE_GEO_CACHE_DIR="$(cd "${caches[0]}" && pwd)"
    fi
fi
job=$(sbatch --parsable --nodes=1 --time="${MP_GEO_B_TIME:-01:30:00}" --job-name=geo-struct-B \
    scripts/benchmark.sbatch geo-structural-probe "$root" "$probe" "$out" "$source" --train --steps 4000)
echo "Training job: $job"
echo "Return report: $out/training.json"
