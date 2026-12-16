#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_dir"
mkdir -p logs

MP_PROJECT_DIR="$project_dir" MP_EPOCHS="${MP_EPOCHS:-400}" \
    MP_SAMPLE_NODES="${MP_SAMPLE_NODES:-8192}" \
    sbatch --export=ALL scripts/cluster_ori_baseline.sbatch \
    --modes independent shared_mesh direct_slice interface --qoi "$@"
