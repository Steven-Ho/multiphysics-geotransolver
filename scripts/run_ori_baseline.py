"""Run three ORI baselines on shared samples and export comparison tables."""
import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path
import subprocess
import sys

import yaml


MODES = ("legacy_geo", "independent", "interface")


def invoke(command, config, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    subprocess.run([sys.executable, "-m", "mpgeo", command, "--config", str(path)], check=True)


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
    if not (legacy / "tfai/models/_vendor/geotransolver2/__init__.py").is_file():
        raise SystemExit(f"Portable GeoTransolver missing under {legacy}; set MP_TURBINE_ROOT.")
    if args.epochs < 1 or args.nodes < 1 or args.interface_nodes < 1:
        raise SystemExit("Epoch and node counts must be positive.")
    print(f"ORI baseline: PyTorch {torch.__version__}, {torch.empty(1, device=args.device).device}", flush=True)
    root.mkdir(parents=True, exist_ok=False)
    config["cpu_threads"] = args.cpus
    config["data"].update(root=str(args.data.resolve()), prepared=str(root / "prepared"))
    config["data"]["limits"] = dict(
        fluid=args.nodes, thermal=args.nodes, structural=args.nodes, interface=args.interface_nodes
    )
    (root / "provenance.json").write_text(json.dumps(dict(
        torch=torch.__version__, device=args.device, seed=config["seed"],
        multiphysics_commit=revision(Path.cwd()), turbine_commit=revision(legacy),
        turbine_root=str(legacy), epochs=args.epochs, modes=MODES,
    ), indent=2) + "\n")
    invoke("prepare", config, root / "prepare.yaml")

    fields, performance = [], []
    for mode in MODES:
        print(f"\n=== {mode} ===", flush=True)
        trial = deepcopy(config)
        trial_root = root / mode
        trial["model"]["coupling"] = mode
        if mode == "legacy_geo":
            trial["model"].update(
                legacy_root=str(legacy), global_dim=len(config["schema"]["condition_scales"])
            )
        trial["training"].update(
            epochs=args.epochs, device=args.device, output=str(trial_root / "training")
        )
        trial["inference"].update(
            device=args.device, checkpoint=str(trial_root / "training" / "best.pt"),
            output=str(trial_root / "prediction"),
        )
        path = trial_root / "config.yaml"
        invoke("train", trial, path)
        invoke("predict", trial, path)
        performance.append(dict(
            model=mode, **json.loads((trial_root / "training/summary.json").read_text())
        ))
        write_table(root / "training_comparison.csv", performance)
        for metrics_file in sorted((trial_root / "prediction").glob("*.metrics.json")):
            metrics = json.loads(metrics_file.read_text())
            for field, result in metrics.items():
                if isinstance(result, dict):
                    row = dict(metric=field, value=None, **result)
                else:
                    row = dict(metric=field, value=result, mae=None, rmse=None, relative_l2=None)
                fields.append(dict(model=mode, case=metrics_file.name.removesuffix(".metrics.json"), **row))
        write_table(root / "field_comparison.csv", fields)
    print(f"Comparison tables: {root}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--turbine-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--nodes", type=int, default=8192)
    parser.add_argument("--interface-nodes", type=int, default=1024)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
