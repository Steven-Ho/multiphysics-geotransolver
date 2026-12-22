"""Five-epoch performance measurements for the eight cached-tree ISLA variants."""
import argparse
import json
import tarfile
from pathlib import Path

import torch

from .. import parallel
from .report import table
from .train import train

NAMES = [f"{model}-{tree}" for tree in ("T4", "T5")
         for model in ("I0", "I1", "I3", "Ilocal")]


def report(output, root):
    rows = []
    for name in NAMES:
        row = json.loads((output / name / "summary.json").read_text())
        history = json.loads((output / name / "history.json").read_text())
        for key in ("train_forward_seconds", "backward_seconds", "gradient_sync_seconds",
                    "validation_forward_seconds", "tree_build_seconds"):
            row["cold_" + key] = history[0][key]
            row["steady_" + key] = sum(epoch[key] for epoch in history[1:]) / (len(history)-1)
        row["estimated_400_seconds"] = row["cold_epoch_seconds"] + 399 * row["steady_epoch_seconds"]
        row["estimated_400_gpu_hours"] = row["ranks"] * row["estimated_400_seconds"] / 3600
        row["single_gpu_reference_seconds"] = None
        row["speedup"] = None
        if name.startswith("I3-"):
            history = json.loads((root / "tree25" / name.split("-")[1] / "history.json").read_text())
            base = (history[-1]["seconds"] - history[0]["seconds"]) / (len(history) - 1)
            row.update(single_gpu_reference_seconds=base, speedup=base / row["steady_epoch_seconds"])
        rows.append(row)
    table(output / "performance.csv", rows)


def package_report(output):
    """Keep the transfer archive small and preserve per-model paths."""
    archive = output.with_suffix(output.suffix + ".tar.gz")
    temporary = archive.with_suffix(".tmp")
    files = [output / "REPORT.md", *sorted(output.glob("*.csv")), *sorted(output.glob("*.png"))]
    files.extend(output / name / filename for name in NAMES
                 for filename in ("history.json", "summary.json"))
    with tarfile.open(temporary, "w:gz") as bundle:
        for path in files:
            bundle.add(path, arcname=path.relative_to(output.parent), recursive=False)
    temporary.replace(archive)
    print(f"Return archive: {archive}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--slot", type=int, choices=range(len(NAMES)))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--formal", action="store_true", help="Train for 400 epochs and report scores")
    args = parser.parse_args()
    if args.slot is None:
        if args.formal:
            from .report import report as field_report

            field_report(args.root, args.output.resolve(), NAMES)
            package_report(args.output.resolve())
        else:
            report(args.output, args.root)
        return
    with parallel.runtime(args.device) as device:
        if torch.device(device).type == "cuda" and parallel.size() != 16:
            raise ValueError("Performance measurement requires 16 GPU ranks")
        if args.formal:
            train(args.root, "isla400", NAMES[args.slot], 400, torch.device(device),
                  1048576, True, formal_output=args.output)
        else:
            train(args.root, "isla-perf", NAMES[args.slot], 5, torch.device(device),
                  1048576, True, performance_output=args.output)


if __name__ == "__main__":
    main()
