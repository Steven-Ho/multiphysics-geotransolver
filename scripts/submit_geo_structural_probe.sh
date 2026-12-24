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
out=$(mktemp -d "$probe/geo_structural_B_probe.XXXXXXXX")
job=$(sbatch --parsable --nodes=1 --time=01:00:00 --job-name=geo-struct-B-probe \
    scripts/benchmark.sbatch geo-structural-probe "$root" "$probe" "$out" "$source")
echo "Probe job: $job"
echo "Return report: $out/probe.json"
