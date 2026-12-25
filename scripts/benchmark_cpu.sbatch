#!/bin/bash
#SBATCH --job-name=mpbench-cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --get-user-env
#SBATCH --output=logs/mpbench_cpu_%j.out
#SBATCH --error=logs/mpbench_cpu_%j.err
set -euo pipefail
case "$1" in
  prepare|report|isla-perf-report|mean-field-prepare|mean-field-report|mean-scale-prepare|mean-scale-report|g0-full-prep|g0-diagnostics-report|geo-domain-report|geo-cases-prepare|geo-cases-report|geo-pressure-report|pod-residual|geo-spatial-prep|geo-spatial-report|geo-condition-report|interface-audit|flow-heat) exec bash scripts/benchmark.sbatch "$@" ;;
  *) exit 2 ;;
esac
