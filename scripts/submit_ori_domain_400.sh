#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_dir"
mkdir -p logs

MP_EPOCHS=400 MP_SAMPLE_NODES=0 MP_PROJECT_DIR="$project_dir" \
    sbatch --export=ALL scripts/cluster_ori_domain_8gpu.sbatch
