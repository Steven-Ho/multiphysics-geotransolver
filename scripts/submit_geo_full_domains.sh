#!/bin/bash
set -euo pipefail
phase=${1:?Specify probe or train}
root=${2:-runs/benchmark_ori/standard_01}
probe=${3:-"$root/g0_full_probe.sjxKXzsH"}
source=${4:-../turbine-surrogate}
test -s "$root/manifest.json"
test -s "$probe/prepared.json"
test -f "$source/tfai/models/_vendor/geotransolver2/__init__.py"
for domain in fluid thermal; do
    for field in xyz features mean; do
        test -f "$probe/$domain-$field.npy"
    done
done
mkdir -p logs
case "$phase" in
    probe)
        out=$(mktemp -d "$probe/geo_full_probe.XXXXXXXX")
        options=(--steps 7)
        walltime=${MP_GEO_DOMAIN_TIME:-01:00:00}
        ;;
    train)
        baseline=${5:?Supply the completed geo_full_probe directory}
        for domain in fluid thermal; do
            # Require a complete probe report before using its cache for training.
            if [[ ! -s "$baseline/$domain/probe.json" ]]; then
                echo "Missing probe report for $domain in $baseline" >&2
                exit 2
            fi
        done
        walltime=${MP_GEO_DOMAIN_TIME:?Supply a Slurm time limit based on measured probe throughput}
        out=${6:-}
        if [[ -z "$out" ]]; then out=$(mktemp -d "$probe/geo_full_train.XXXXXXXX"); fi
        options=(--train --steps 4000)
        ;;
    *) echo "Specify probe or train" >&2; exit 2 ;;
esac
jobs=()
for domain in fluid thermal; do
    mkdir -p "$out/$domain"
    if [[ "$phase" == train ]]; then
        export TURBINE_GEO_CACHE_DIR="$(cd "$baseline/$domain" && pwd)/neighbors"
    else
        export TURBINE_GEO_CACHE_DIR="$(cd "$out/$domain" && pwd)/neighbors"
    fi
    job=$(sbatch --parsable --nodes=1 --time="$walltime" --job-name="geo-$domain-$phase" \
        scripts/benchmark.sbatch geo-structural-probe "$root" "$probe" "$out/$domain" "$source" \
        --physics "$domain" "${options[@]}")
    jobs+=("${job%%;*}")
    echo "$domain $phase job: $job"
done
cpu=()
if [[ -n "${MP_CPU_PARTITION:-}" ]]; then cpu+=(--partition="$MP_CPU_PARTITION"); fi
if [[ "$phase" == probe ]]; then name=probe.json; else name=training.json; fi
report=$(sbatch --parsable --job-name=geo-full-report --kill-on-invalid-dep=yes \
    --dependency="afterok:${jobs[0]}:${jobs[1]}" "${cpu[@]}" \
    scripts/benchmark_cpu.sbatch geo-domain-report "$out" "$name")
echo "Report job: $report"
echo "Run directory: $out"
echo "Return archive: $out.tar.gz"
