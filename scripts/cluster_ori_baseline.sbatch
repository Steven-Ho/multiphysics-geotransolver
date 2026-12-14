#!/bin/bash
#SBATCH --job-name=mpgeo-ori
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --get-user-env
#SBATCH --output=logs/mpgeo_ori_%j.out
#SBATCH --error=logs/mpgeo_ori_%j.err

set -eo pipefail
cd "${MP_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$HOME/Projects/multiphysics-geotransolver}}"
exec bash scripts/cluster_smoke.sbatch --ori-baseline "$@"
