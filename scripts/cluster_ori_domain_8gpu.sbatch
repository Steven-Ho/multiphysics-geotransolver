#!/bin/bash
#SBATCH --job-name=mpgeo-ori-domain
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --get-user-env
#SBATCH --output=logs/mpgeo_ori_domain_%j.out
#SBATCH --error=logs/mpgeo_ori_domain_%j.err

set -eo pipefail
cd "${MP_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$HOME/Projects/multiphysics-geotransolver}}"
export MP_SAMPLE_NODES="${MP_SAMPLE_NODES:-0}"
export MP_RUN_DIR="${MP_RUN_DIR:-runs/ori_domain_8gpu/${SLURM_JOB_ID:-local-$$}}"
export MP_THREADS_PER_RANK="${MP_THREADS_PER_RANK:-4}"
exec bash scripts/cluster_smoke.sbatch --ori-baseline --ranks 8 --match-capacity "$@"
