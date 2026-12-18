#!/bin/bash
#SBATCH --job-name=mpgeo-smoke
#SBATCH --nodes=1
#SBATCH --exclusive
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
venv="${MP_VENV:-}"
if [[ -z "$venv" && -n "${SLURM_JOB_ID:-}" && -z "${MP_PYTHON:-}" ]]; then
  turbine_venv="${TURBINE_VENV:-$HOME/venvs/turbine-metax}"
  if [[ -x "$turbine_venv/bin/python" ]]; then
    venv="$turbine_venv"
  fi
fi
if [[ -n "$venv" ]]; then
  if [[ ! -r "$venv/bin/activate" || ! -x "$venv/bin/python" ]]; then
    echo "Invalid Python virtual environment: $venv. Set MP_VENV to the environment directory." >&2
    exit 2
  fi
  source "$venv/bin/activate"
fi
set -u

if [[ -n "${MP_PYTHON:-}" ]]; then
  python_command="$MP_PYTHON"
elif [[ -n "$venv" ]]; then
  python_command="$venv/bin/python"
elif command -v python >/dev/null 2>&1; then
  python_command=python
else
  python_command=python3
fi
if ! python_bin="$(command -v "$python_command")"; then
  echo "Python interpreter '$python_command' not found. Set MP_VENV or MP_PYTHON to the cluster PyTorch environment." >&2
  exit 2
fi
printf 'Python executable: %s\n' "$python_bin"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${MP_THREADS_PER_RANK:-${SLURM_CPUS_PER_TASK:-4}}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

project_dir="${MP_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$HOME/Projects/multiphysics-geotransolver}}"
data_root="${MP_DATA_ROOT:-$HOME/Dataset/Data_TH}"
device="${MP_DEVICE:-cuda:0}"
job_id="${SLURM_JOB_ID:-local-$$}"
cd "$project_dir"
if [[ "${1:-}" == --ori-baseline ]]; then
  shift
  exec "$python_bin" scripts/run_ori_baseline.py \
    --data "$data_root" --output "${MP_RUN_DIR:-runs/ori_baseline/$job_id}" \
    --turbine-root "${MP_TURBINE_ROOT:-$HOME/Projects/turbine-surrogate}" \
    --device "$device" --cpus "$OMP_NUM_THREADS" \
    --epochs "${MP_EPOCHS:-25}" --nodes "${MP_SAMPLE_NODES:-8192}" \
    --interface-nodes "${MP_INTERFACE_NODES:-1024}" "$@"
fi
run_dir="${MP_RUN_DIR:-runs/cluster_smoke/$job_id}"

mkdir -p "$run_dir"
config="$run_dir/config.yaml"

"$python_bin" - "$config" "$data_root" "$run_dir" "$device" "${SLURM_CPUS_PER_TASK:-4}" <<'PY'
from pathlib import Path
import sys
import os

import torch
import yaml

config_path, data_root, run_dir, device, cpu_threads = sys.argv[1:]
run = Path(run_dir).resolve()
recipe = os.environ.get("MP_RECIPE", "data_th_smoke")
config = yaml.safe_load(Path(f"configs/{recipe}.yaml").read_text())
if config["model"].get("backbone") == "isla":
    config["model"]["coupling"] = os.environ.get("MP_COUPLING", "cht")
    if config["model"]["coupling"] in ("independent", "sequential"):
        config["loss"]["interface_temperature"] = 0
    print("ISLA", recipe, config["model"], flush=True)
config["cpu_threads"] = int(cpu_threads)
config["data"].update(root=data_root, prepared=str(run / "prepared"))
config["training"].update(device=device, epochs=int(os.environ.get("MP_EPOCHS", "1")), output=str(run / "training"))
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
