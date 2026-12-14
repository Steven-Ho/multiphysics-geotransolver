#!/bin/bash
#SBATCH --job-name=mpgeo-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --get-user-env
#SBATCH --output=logs/mpgeo_smoke_%j.out
#SBATCH --error=logs/mpgeo_smoke_%j.err

set -eo pipefail

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  module purge
  module load "${MP_MODULE:-conda-py31010/3.10.10}"
fi
if [[ -n "${MP_VENV:-}" ]]; then
  source "$MP_VENV/bin/activate"
fi
set -u

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

project_dir="${MP_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$HOME/Projects/multiphysics-geotransolver}}"
data_root="${MP_DATA_ROOT:-$HOME/Dataset/Data_TH}"
python_bin="${MP_PYTHON:-python}"
device="${MP_DEVICE:-cuda:0}"
job_id="${SLURM_JOB_ID:-local-$$}"
run_dir="${MP_RUN_DIR:-runs/cluster_smoke/$job_id}"

cd "$project_dir"
mkdir -p "$run_dir"
config="$run_dir/config.yaml"

"$python_bin" - "$config" "$data_root" "$run_dir" "$device" "${SLURM_CPUS_PER_TASK:-4}" <<'PY'
from pathlib import Path
import sys

import torch
import yaml

config_path, data_root, run_dir, device, cpu_threads = sys.argv[1:]
run = Path(run_dir).resolve()
config = yaml.safe_load(Path("configs/data_th_smoke.yaml").read_text())
config["cpu_threads"] = int(cpu_threads)
config["data"].update(root=data_root, prepared=str(run / "prepared"))
config["training"].update(device=device, epochs=1, output=str(run / "training"))
config["inference"].update(
    device=device,
    checkpoint=str(run / "training" / "best.pt"),
    output=str(run / "prediction"),
)

# Fail before reading the raw cases if the job cannot allocate on its target device.
resolved = torch.empty(1, device=device).device
print(f"PyTorch {torch.__version__}, device {resolved}", flush=True)
print(f"Data: {data_root}\nRun: {run}", flush=True)
Path(config_path).write_text(yaml.safe_dump(config, sort_keys=False))
PY

"$python_bin" -m mpgeo prepare --config "$config"
"$python_bin" -m mpgeo train --config "$config"
"$python_bin" -m mpgeo predict --config "$config"
