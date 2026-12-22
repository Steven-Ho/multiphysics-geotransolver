#!/bin/bash
set -euo pipefail
root=${1:-runs/benchmark_ori/standard_01}
test -f "$root/manifest.json"
mkdir -p logs
out=$(mktemp -d "$root/isla_parity.XXXXXXXX")
echo "Reports: $out"
for theta in 1 2; do
    reference="$out/theta-$theta.pt"
    job=$(sbatch --parsable --nodes=1 --gres=gpu:1 --time=00:30:00 \
        --job-name="isla-ref-$theta" scripts/benchmark.sbatch isla-parity-reference \
        "$root" "$reference" --theta "$theta")
    check=$(sbatch --parsable --nodes=2 --time=00:30:00 \
        --job-name="isla-parity-$theta" --dependency="afterok:${job%%;*}" \
        --kill-on-invalid-dep=yes scripts/benchmark.sbatch isla-parity \
        "$root" "$out/theta-$theta.json" --theta "$theta" --reference "$reference")
    echo "theta=$theta reference=$job parity=$check"
done
