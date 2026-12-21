#!/bin/bash
set -euo pipefail
mkdir -p logs
root=${1:?supply run directory}
stage=${2:-screen}
script=scripts/benchmark.sbatch
pairs=${MP_PAIRS:-1048576}
cpu=(--nodes=1 --mem="${MP_CPU_MEM:-128G}")
if [[ -n "${MP_CPU_PARTITION:-}" ]]; then cpu+=(--partition="$MP_CPU_PARTITION"); fi
dependency=()
submit() {
    local job
    job=$(sbatch --parsable "${dependency[@]}" "$@")
    dependency=(--dependency="afterok:${job%%;*}")
    printf 'Submitted %s %s\n' "$job" "$*"
}
case "$stage" in
  screen|full-probe)
    size=standard
    if [[ "$stage" == full-probe ]]; then size=full; fi
    if [[ ! -f "$root/manifest.json" ]]; then
        submit "${cpu[@]}" scripts/benchmark_cpu.sbatch prepare "$root" --size "$size"
    fi
    probe_nodes=1
    if [[ "$stage" == full-probe ]]; then probe_nodes=${MP_FULL_NODES:-2}; fi
    submit --array=0-1 --nodes="${MP_PROBE_NODES:-$probe_nodes}" "$script" probe "$root" --pairs "$pairs"
    if [[ "$stage" == full-probe ]]; then exit 0; fi
    submit --nodes="${MP_SCREEN_NODES:-2}" --time="${MP_SCREEN_TIME:-2-00:00:00}" "$script" screen "$root" --pairs "$pairs"
    ;;
  core)
    submit --array=0-5%"${MP_CORE_PARALLEL:-6}" --nodes="${MP_CORE_NODES:-1}" --time="${MP_CORE_TIME:-5-00:00:00}" "$script" core "$root" --pairs "$pairs"
    ;;
  full)
    source_run=${3:?supply standard run}
    submit --array=0-1 --nodes="${MP_FULL_NODES:-2}" --time="${MP_FULL_TIME:-5-00:00:00}" "$script" full "$root" --source "$source_run" --pairs "$pairs"
    ;;
  *) exit 2 ;;
esac
extra=()
if [[ "$stage" == full ]]; then extra=(--source "$source_run"); fi
submit "${cpu[@]}" scripts/benchmark_cpu.sbatch report "$root" --stage "$stage" "${extra[@]}"
