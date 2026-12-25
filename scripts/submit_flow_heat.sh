#!/bin/bash
set -euo pipefail
data=${1:?Pass the existing geo_cases directory containing the fluid and thermal best.pt files}
root=${2:-runs/benchmark_ori/standard_01}
mean=${3:-"$root/g0_full_probe.sjxKXzsH"}
source=${4:-../turbine-surrogate}
test -s "$data/cases.json"
test -s "$mean/prepared.json"
test -s "$source/tfai/models/_vendor/geotransolver2/__init__.py"
for domain in fluid thermal; do
    test -s "$data/$domain/best.pt"
    for i in {001..007}; do test -s "$data/case${i}-$domain.npy"; done
done
mkdir -p logs
out=${5:-}
if [[ -z "$out" ]]; then
    out=$(mktemp -d "$mean/flow_heat.XXXXXXXX")
else
    test -d "$out"
fi
echo "Output: $out"
cpu=()
if [[ -n "${MP_CPU_PARTITION:-}" ]]; then cpu+=(--partition="$MP_CPU_PARTITION"); fi
jobs=()
if [[ -s "$out/topology.json" && -s "$out/thermal-graph.npz" && -s "$out/interface.npz" ]]; then
    echo "topology=reused"
else
    prep=$(sbatch --parsable --job-name=flow-heat-topology --time=01:00:00 --mem=24G \
        "${cpu[@]}" scripts/benchmark_cpu.sbatch flow-heat topology "$out" "$mean")
    echo "topology=$prep"
    jobs+=("${prep%%;*}")
fi
for domain in fluid thermal; do
    if [[ -s "$out/$domain-export.json" ]]; then
        complete=true
        for i in {001..007}; do
            if [[ ! -s "$out/case${i}-$domain-pred.npy" ]]; then complete=false; fi
        done
        if $complete; then
            echo "$domain=reused"
            continue
        fi
    fi
    nodes=${MP_FLOW_HEAT_NODES:-2}
    cache="$data/$domain/neighbors"
    if [[ -d "$cache" ]]; then
        export TURBINE_GEO_CACHE_DIR="$(cd "$cache" && pwd)"
    else
        mkdir -p "$out/$domain-neighbors"
        export TURBINE_GEO_CACHE_DIR="$(cd "$out/$domain-neighbors" && pwd)"
    fi
    job=$(sbatch --parsable --nodes="$nodes" --time="${MP_FLOW_HEAT_EXPORT_TIME:-03:00:00}" --job-name="wall-export-$domain" \
        scripts/benchmark.sbatch geo-cases "$root" "$mean" "$data" --data "$data" \
        --source "$source" --physics "$domain" --export-temperature "$out")
    jobs+=("${job%%;*}")
    echo "$domain=$job"
done
dependency=()
if (( ${#jobs[@]} )); then
    dep=$(IFS=:; echo "${jobs[*]}")
    dependency=(--dependency="afterok:$dep" --kill-on-invalid-dep=yes)
fi
fit=$(sbatch --parsable --job-name=fit-flow-heat --time=02:00:00 --mem=24G \
    "${dependency[@]}" "${cpu[@]}" scripts/benchmark_cpu.sbatch flow-heat fit "$out" "$data")
echo "fit=$fit"
echo "Return archive: $out.tar.gz"
