#!/bin/bash
set -euo pipefail
root=${1:-runs/benchmark_ori/standard_01}
probe=${2:-"$root/g0_full_probe.sjxKXzsH"}
test -s "$root/manifest.json"
test -s "$probe/prepared.json"
mkdir -p logs
out=$(mktemp -d "$probe/train-12000.XXXXXXXX")
job=$(sbatch --parsable --job-name=g0-full-12000 --time="${MP_G0_TIME:-03:00:00}" \
    scripts/benchmark.sbatch g0-full-train "$root" "$probe" \
    --steps 12000 --schedule-steps 12000 --run-name "${out##*/}")
echo "training=$job"
echo "Return report: $out/training.json"
