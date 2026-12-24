#!/bin/bash
set -euo pipefail
root=${1:-runs/benchmark_ori/standard_01}
probe=${2:-"$root/g0_full_probe.sjxKXzsH"}
if [[ ! -s "$probe/train/step-4000.pt" || ! -s "$probe/prepared.json" ]]; then
    echo "Missing checkpoint or prepared mean-field metadata in $probe" >&2
    exit 2
fi
mkdir -p logs
out=$(mktemp -d "$probe/g0_step4000.XXXXXXXX")
cpu=()
if [[ -n "${MP_CPU_PARTITION:-}" ]]; then cpu+=(--partition="$MP_CPU_PARTITION"); fi
job=$(sbatch --parsable --nodes=1 --time=00:30:00 --job-name=g0-diagnostics \
    scripts/benchmark.sbatch g0-diagnostics "$root" "$probe" "$out")
report=$(sbatch --parsable --job-name=g0-diagnostics-report --mem=8G "${cpu[@]}" \
    --dependency="afterok:${job%%;*}" --kill-on-invalid-dep=yes \
    scripts/benchmark_cpu.sbatch g0-diagnostics-report "$root" "$probe" "$out")
echo "inference=$job report=$report"
echo "Return archive: $out.tar.gz"
