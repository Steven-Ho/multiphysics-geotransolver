#!/bin/bash
#SBATCH --job-name=mpbench
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --get-user-env
#SBATCH --output=logs/mpbench_%j.out
#SBATCH --error=logs/mpbench_%j.err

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
export OMP_NUM_THREADS="${MP_THREADS_PER_RANK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

project_dir="${MP_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$HOME/Projects/multiphysics-geotransolver}}"
data_root="${MP_DATA_ROOT:-$HOME/Dataset/Data_TH}"
cd "$project_dir"

export MP_QUEUE="${SLURM_JOB_ID:-local-$$}-${SLURM_RESTART_COUNT:-0}"
case "$1" in
  screen|geo400|tree25)
    srun --nodes="$SLURM_JOB_NUM_NODES" --ntasks="$SLURM_JOB_NUM_NODES" --ntasks-per-node=1 --kill-on-bad-exit=1 \
      "$python_bin" -m mpgeo.benchmark "$@" --defer-report
    ;;
  mean-scale)
    root=$2
    out=$3
    family=$4
    shift 4
    if [[ "${1:-}" == --probe ]]; then
      designs=(524288-128 131072-256)
    else
      designs=(36831-128 131072-128 524288-128 131072-64 131072-256)
    fi
    pids=()
    for design in "${designs[@]}"; do
      model="$family-$design"
      suffix=train
      if [[ "${1:-}" == --probe ]]; then suffix=probe; fi
      srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=4 --gres=gpu:1 \
        "$python_bin" -m mpgeo.benchmark.mean_scale train "$root" "$out" --model "$model" "$@" \
        > "$out/$model.$suffix.log" 2>&1 &
      pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    exit "$status"
    ;;
  mean-scale-prepare|mean-scale-report)
    phase=${1#mean-scale-}
    shift
    exec "$python_bin" -m mpgeo.benchmark.mean_scale "$phase" "$@" --raw "$data_root"
    ;;
  mean-field)
    shift
    pids=()
    for model in GA GB GC IA IB IC; do
      srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=4 --gres=gpu:1 \
        "$python_bin" -m mpgeo.benchmark.mean_field train "$@" --model "$model" \
        > "${2}/${model}.log" 2>&1 &
      pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    exit "$status"
    ;;
  mean-field-prepare|mean-field-report)
    phase=${1#mean-field-}
    shift
    exec "$python_bin" -m mpgeo.benchmark.mean_field "$phase" "$@" --raw "$data_root"
    ;;
  g0-full-prep)
    shift
    exec "$python_bin" -m mpgeo.benchmark.g0_full_probe prepare "$@" --raw "$data_root"
    ;;
  g0-full-probe|g0-full-train)
    phase=run
    if [[ "$1" == g0-full-train ]]; then phase=train; fi
    shift
    exec srun --nodes=1 --ntasks=1 --gres=gpu:8 --kill-on-bad-exit=1 \
      "$python_bin" -m torch.distributed.run --standalone --nproc-per-node=8 \
      -m mpgeo.benchmark.g0_full_probe "$phase" "$@"
    ;;
  pod-residual)
    shift
    exec "$python_bin" -m mpgeo.benchmark.pod_residual "$@"
    ;;
  geo-cases-prepare)
    shift
    exec "$python_bin" -m mpgeo.benchmark.geo_cases prepare "$@" --raw "$data_root"
    ;;
  flow-heat)
    shift
    exec "$python_bin" -m mpgeo.benchmark.flow_heat "$@" --raw "$data_root"
    ;;
  interface-audit)
    shift
    exec "$python_bin" -m mpgeo.benchmark.interface_audit "$@" --raw "$data_root"
    ;;
  geo-spatial-prep)
    shift
    exec "$python_bin" -m mpgeo.benchmark.geo_spatial "$@"
    ;;
  geo-condition-report)
    out=$2
    tar -czf "$out.tmp" -C "$out" pod-spatial.json linear-spatial.json \
      mean-residual.json anchor-residual.json global-token.json output-pressure.json \
      global-token/training.json output-pressure/training.json
    mv "$out.tmp" "$out.tar.gz"
    echo "Return archive: $out.tar.gz"
    ;;
  geo-spatial-report)
    out=$2
    tar -czf "$out.tmp" -C "$out" spatial.json \
      pod-spatial/structural/training.json linear-spatial/structural/training.json
    mv "$out.tmp" "$out.tar.gz"
    echo "Return archive: $out.tar.gz"
    ;;
  geo-cases)
    shift
    export TURBINE_GEO_QUERY_BACKEND=kdtree
    export MASTER_ADDR
    MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n '1p')
    export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
    count="$SLURM_JOB_NUM_NODES"
    exec srun --nodes="$count" --ntasks="$count" --ntasks-per-node=1 --kill-on-bad-exit=1 \
      bash -c 'exec "$1" -m torch.distributed.run --nnodes="$SLURM_JOB_NUM_NODES" \
        --nproc-per-node=8 --node-rank="$SLURM_NODEID" --master-addr="$MASTER_ADDR" \
        --master-port="$MASTER_PORT" -m mpgeo.benchmark.geo_cases train "${@:2}"' \
      launcher "$python_bin" "$@"
    ;;
  geo-pressure-report)
    out=$2
    data=$3
    files=()
    for mode in mean-residual anchor-residual; do
      for physics in fluid thermal structural; do
        files+=("$mode/$physics/training.json")
      done
    done
    direct=()
    for physics in fluid thermal structural; do
      if [[ -s "$data/$physics/training.json" ]]; then
        direct+=("$physics/training.json")
      fi
    done
    tar -czf "$out.tmp" -C "$out" "${files[@]}" -C "$(cd "$data" && pwd)" cases.json "${direct[@]}"
    mv "$out.tmp" "$out.tar.gz"
    echo "Return archive: $out.tar.gz"
    ;;
  geo-cases-report)
    out=$2
    tar -czf "$out.tmp" -C "$out" cases.json \
      fluid/training.json thermal/training.json structural/training.json
    mv "$out.tmp" "$out.tar.gz"
    echo "Return archive: $out.tar.gz"
    ;;
  geo-domain-report)
    out=$2
    name=$3
    tar -czf "$out.tmp" -C "$out" "fluid/$name" "thermal/$name"
    mv "$out.tmp" "$out.tar.gz"
    echo "Return archive: $out.tar.gz"
    ;;
  geo-structural-probe)
    shift
    export TURBINE_GEO_QUERY_BACKEND=kdtree
    exec srun --nodes=1 --ntasks=1 --gres=gpu:8 --kill-on-bad-exit=1 \
      "$python_bin" -m torch.distributed.run --standalone --nproc-per-node=8 \
      -m mpgeo.benchmark.geo_structural_probe "$@"
    ;;
  g0-diagnostics)
    shift
    exec srun --nodes=1 --ntasks=1 --gres=gpu:8 --kill-on-bad-exit=1 \
      "$python_bin" -m torch.distributed.run --standalone --nproc-per-node=8 \
      -m mpgeo.benchmark.g0_diagnostics predict "$@"
    ;;
  g0-diagnostics-report)
    shift
    exec "$python_bin" -m mpgeo.benchmark.g0_diagnostics report "$@"
    ;;
  native)
    shift
    if [[ "$SLURM_JOB_NUM_NODES" != 1 ]]; then exit 2; fi
    exec "$python_bin" -m torch.distributed.run --standalone --nproc-per-node=8 \
      -m mpgeo.benchmark.native "$@" --raw "$data_root"
    ;;
  isla-parity-reference)
    shift
    exec srun --nodes=1 --ntasks=1 --gres=gpu:1 --kill-on-bad-exit=1 \
      "$python_bin" -m mpgeo.benchmark.isla_parity "$@" --device cuda:0
    ;;
  isla-parity|isla-perf)
    entry="mpgeo.benchmark.isla_${1#isla-}"
    if [[ "$1" == isla-perf ]]; then set -- "$@" --slot "$SLURM_ARRAY_TASK_ID"; fi
    shift
    export MASTER_ADDR
    MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n '1p')
    export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
    srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --kill-on-bad-exit=1 \
      bash -c 'exec "$1" -m torch.distributed.run --nnodes=2 --nproc-per-node=8 \
        --node-rank="$SLURM_NODEID" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
        -m "$2" "${@:3}"' launcher "$python_bin" "$entry" "$@"
    ;;
  isla-perf-report)
    shift
    exec "$python_bin" -m mpgeo.benchmark.isla_perf "$@"
    ;;
  core|probe|full)
    export MASTER_ADDR
    MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n '1p')
    export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
    srun --nodes="$SLURM_JOB_NUM_NODES" --ntasks="$SLURM_JOB_NUM_NODES" --ntasks-per-node=1 --kill-on-bad-exit=1 \
      bash -c 'exec "$1" -m torch.distributed.run --nnodes="$SLURM_JOB_NUM_NODES" \
        --nproc-per-node=8 --node-rank="$SLURM_NODEID" --master-addr="$MASTER_ADDR" \
        --master-port="$MASTER_PORT" -m mpgeo.benchmark "${@:2}" --slot="$SLURM_ARRAY_TASK_ID"' \
        launcher "$python_bin" "$@"
    ;;
  *) exec "$python_bin" -m mpgeo.benchmark "$@" --raw "$data_root" ;;
esac
