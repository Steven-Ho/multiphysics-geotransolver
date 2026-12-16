#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_dir"
mkdir -p logs

MP_PROJECT_DIR="$project_dir" MP_EPOCHS="${MP_EPOCHS:-400}" MP_SAMPLE_NODES=0 \
    sbatch --export=ALL scripts/cluster_ori_domain_8gpu.sbatch \
    --modes independent shared_mesh direct_slice interface --full-solids --no-match-capacity --qoi "$@"
