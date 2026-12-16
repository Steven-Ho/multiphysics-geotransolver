"""Run ORI baselines and export comparison tables."""
import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path
import subprocess
import sys

import yaml

from ori_flow_reference import evaluate_flow


MODES = ("independent", "interface")
EXTRA_MODES = ("shared_mesh", "direct_slice")
ORI_FLUID_NODES = 4_911_626
MATCHED_MODELS = {
    "independent": dict(width=76, depth=3),
    "interface": dict(width=60, depth=3),
}


def invoke(command, config, path, ranks=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    launch = [sys.executable, "-m"]
    if ranks > 1:
        launch += ["torch.distributed.run", "--standalone", f"--nproc-per-node={ranks}", "--module"]
    subprocess.run([*launch, "mpgeo", command, "--config", str(path)], check=True)


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def revision(path):
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, text=True, capture_output=True)
    return result.stdout.strip() if result.returncode == 0 else None


def run(args):
    import torch

    root = args.output.resolve()
    config = yaml.safe_load(Path("configs/data_th_ori.yaml").read_text())
    legacy = args.turbine_root.resolve()
    if args.ranks < 1 or (args.ranks > 1 and args.include_legacy):
        raise SystemExit("Use a positive rank count; run legacy GeoTransolver through its original domain-parallel driver.")
    if args.capacity_probe and args.include_legacy:
        raise SystemExit("The capacity probe runs the interface model only.")
    modes = ("interface",) if args.capacity_probe else MODES
    if args.modes:
        if args.capacity_probe or len(set(args.modes)) != len(args.modes):
            raise SystemExit("Explicit modes must be unique and cannot be combined with a capacity probe.")
        modes = tuple(args.modes)
    if args.include_legacy:
        modes += ("legacy_geo",)
    if args.include_legacy and not (legacy / "tfai/models/_vendor/geotransolver2/__init__.py").is_file():
        raise SystemExit(f"Portable GeoTransolver missing under {legacy}; set MP_TURBINE_ROOT.")
    if args.epochs < 1 or args.nodes < 0 or args.interface_nodes < 1:
        raise SystemExit("Epochs and interface node count must be positive. Fluid node count can be zero.")
    print(f"ORI baseline: PyTorch {torch.__version__}, {torch.empty(1, device=args.device).device}", flush=True)
    root.mkdir(parents=True, exist_ok=False)
    config["cpu_threads"] = args.cpus
    config["data"].update(root=str(args.data.resolve()), prepared=str(root / "prepared"))
    config["data"]["limits"] = dict(
        fluid=args.nodes or None, thermal=None if args.full_solids else args.nodes or 8192,
        structural=None if args.full_solids else args.nodes or 8192, interface=args.interface_nodes,
    )
    if args.capacity_probe:
        config["data"]["splits"]["train"] = ["case001"]
    epochs = 1 if args.capacity_probe else args.epochs
    (root / "provenance.json").write_text(json.dumps(dict(
        torch=torch.__version__, device=args.device, seed=config["seed"],
        multiphysics_commit=revision(Path.cwd()), turbine_commit=revision(legacy) if args.include_legacy else None,
        turbine_root=str(legacy), epochs=epochs, modes=modes, capacity_probe=args.capacity_probe,
        fluid_domain_ranks=args.ranks, matched_capacity=args.match_capacity, qoi=args.qoi,
        limits=config["data"]["limits"],
    ), indent=2) + "\n")
    invoke("prepare", config, root / "prepare.yaml")

    prepared = root / "prepared"
    if args.nodes == 0:
        import numpy as np

        ids = np.arange(1, ORI_FLUID_NODES + 1)
        for path in sorted(prepared.glob("ORI_*.npz")):
            with np.load(path) as case:
                if not np.array_equal(case["fluid_id"], ids):
                    raise ValueError(f"{path.name}: expected all {ORI_FLUID_NODES} native ORI fluid node IDs")
        print(f"Validated {ORI_FLUID_NODES} native fluid node IDs per case", flush=True)

    if args.capacity_probe:
        flow = []
    else:
        flow, _ = evaluate_flow(prepared)
    flow = [dict(model="pressure_interpolation", **entry) for entry in flow]
    response, fields, performance = [], [], []
    if flow:
        write_table(root / "flow_reference_comparison.csv", flow)
    for mode in modes:
        print(f"\n=== {mode} ===", flush=True)
        trial = deepcopy(config)
        trial_root = root / mode
        trial["model"]["coupling"] = mode
        if args.match_capacity and mode in MATCHED_MODELS:
            trial["model"].update(MATCHED_MODELS[mode])
        if mode == "legacy_geo":
            trial["model"].update(
                legacy_root=str(legacy), global_dim=len(config["schema"]["condition_scales"])
            )
        trial["training"].update(
            epochs=epochs, device=args.device, output=str(trial_root / "training")
        )
        trial["inference"].update(
            device=args.device, checkpoint=str(trial_root / "training" / "best.pt"),
            output=str(trial_root / "prediction"),
        )
        path = trial_root / "config.yaml"
        invoke("train", trial, path, args.ranks)
        if args.capacity_probe:
            print(f"Capacity probe complete: {trial_root / 'training/summary.json'}", flush=True)
            return
        eval_config = deepcopy(trial)
        # Extra predictions serve the historical backpressure-response diagnostics.
        eval_config["inference"]["cases"] = [
            str(prepared / f"ORI_case{number:03}.npz") for number in (1, 2, 5, 6, 7)
        ]
        invoke("predict", eval_config, trial_root / "evaluate.yaml", args.ranks)
        model_flow, model_response = evaluate_flow(prepared, trial_root / "prediction")
        flow.extend(dict(model=mode, **entry) for entry in model_flow)
        response.extend(dict(model=mode, **entry) for entry in model_response)
        write_table(root / "flow_reference_comparison.csv", flow)
        write_table(root / "backpressure_response.csv", response)
        performance.append(dict(
            model=mode, **json.loads((trial_root / "training/summary.json").read_text())
        ))
        write_table(root / "training_comparison.csv", performance)
        for number in (6, 7):
            metrics_file = trial_root / "prediction" / f"ORI_case{number:03}.metrics.json"
            metrics = json.loads(metrics_file.read_text())
            for field, result in metrics.items():
                if isinstance(result, dict):
                    row = dict(metric=field, value=None, **result)
                else:
                    row = dict(metric=field, value=result, mae=None, rmse=None, relative_l2=None)
                fields.append(dict(model=mode, case=metrics_file.name.removesuffix(".metrics.json"), **row))
        write_table(root / "field_comparison.csv", fields)
    if args.qoi:
        from ori_qoi import evaluate_qoi

        write_table(root / "qoi_comparison.csv", evaluate_qoi(
            prepared, root, modes, epochs, config, args.device
        ))
    print(f"Comparison tables: {root}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--turbine-root", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES + EXTRA_MODES)
    parser.add_argument("--qoi", action="store_true", help="Fit a case-level QoI MLP and compare field-derived QoIs.")
    parser.add_argument("--include-legacy", action="store_true")
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--match-capacity", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--full-solids", action="store_true",
                        help="Keep all thermal and structural nodes.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--nodes", type=int, default=8192,
                        help="Random nodes per domain; 0 uses all native ORI fluid nodes and samples the solid domains.")
    parser.add_argument("--capacity-probe", action="store_true",
                        help="Run one interface-model update on case001 and validate on case006.")
    parser.add_argument("--interface-nodes", type=int, default=1024)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
