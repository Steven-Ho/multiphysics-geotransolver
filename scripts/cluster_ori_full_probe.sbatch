#!/bin/bash
#SBATCH --job-name=mpgeo-ori-full
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --get-user-env
#SBATCH --output=logs/mpgeo_ori_full_%j.out
#SBATCH --error=logs/mpgeo_ori_full_%j.err

set -eo pipefail
cd "${MP_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$HOME/Projects/multiphysics-geotransolver}}"
export MP_SAMPLE_NODES=0
export MP_RUN_DIR="${MP_RUN_DIR:-runs/ori_full_probe/${SLURM_JOB_ID:-local-$$}}"
exec bash scripts/cluster_smoke.sbatch --ori-baseline --capacity-probe
