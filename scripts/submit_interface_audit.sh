#!/bin/bash
set -euo pipefail
root=${MP_INTERFACE_OUT:-runs/benchmark_ori/standard_01}
mkdir -p logs "$root"
out=$(mktemp -d "$root/interface_audit.XXXXXXXX")
rmdir "$out"
cpu=()
if [[ -n "${MP_CPU_PARTITION:-}" ]]; then cpu+=(--partition="$MP_CPU_PARTITION"); fi
job=$(sbatch --parsable --job-name=ori-interface-audit --cpus-per-task=4 \
    --mem=24G --time=01:30:00 "${cpu[@]}" scripts/benchmark_cpu.sbatch interface-audit "$out" "$@")
echo "job=$job"
echo "Return archive: $out.tar.gz"
