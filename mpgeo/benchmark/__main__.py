"""Run one phase of the ORI benchmark."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

from .. import parallel
from .data import create
from .model import MODES, MAIN
from .report import report
from .train import train


def winners(root):
    def validation(name):
        return json.loads((root / "core" / name / "summary.json").read_text())["validation"]
    return [min((family + m for m in MAIN), key=validation) for family in "GI"]


def run_workers(args, names):
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if devices == [""]:
        devices = [str(i) for i in range(torch.cuda.device_count())]
    if args.device == "cpu":
        devices = [""]
    if not devices:
        raise RuntimeError("No GPU allocated")
    stage = args.root / args.phase
    stage.mkdir(exist_ok=True)
    workers = []
    node = os.environ.get("SLURM_NODEID", "0")
    queue = os.environ.get("MP_QUEUE", f"local-{os.getpid()}")
    for i, gpu in enumerate(devices[:len(names)]):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, MP_QUEUE=queue)
        with (stage / f"worker-{node}-{i}.log").open("w") as log:
            workers.append(subprocess.Popen([sys.executable, "-m", "mpgeo.benchmark",
                                             *sys.argv[1:], "--worker"],
                                            env=env, stdout=log, stderr=subprocess.STDOUT))
    codes = [w.wait() for w in workers]
    if any(codes):
        raise RuntimeError(f"Worker failures {codes}, see {stage}/worker-*.log")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "probe", "screen", "core", "full", "geo400", "tree25", "report"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--raw", type=Path, default=Path.home() / "Dataset/Data_TH")
    parser.add_argument("--size", choices=("standard", "small", "full"), default="standard")
    parser.add_argument("--source", type=Path, help="standard run for full-grid selection")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pairs", type=int, default=1048576)
    parser.add_argument("--no-recompute", action="store_true")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--slot", type=int, help="one distributed model per Slurm array index")
    parser.add_argument("--defer-report", action="store_true")
    parser.add_argument("--stage", choices=("screen", "core", "full", "geo400", "tree25"), default="screen")
    args = parser.parse_args()
    if args.phase == "prepare":
        create(args.root, args.raw, args.size)
        return
    if args.pairs < 1 or (args.epochs is not None and args.epochs < 1):
        parser.error("Positive query budget and epochs required")
    stage = args.stage if args.phase == "report" else args.phase
    if stage == "full":
        if not args.source or json.loads((args.root / "manifest.json").read_text())["size"] != "full":
            parser.error("full requires a full dataset and --source standard_run")
        names = winners(args.source)
    elif stage == "geo400":
        names = ["G0", "G1", "G3", "Glocal"]
    elif stage == "tree25":
        names = [f"T{i}" for i in range(6)]
    elif stage == "probe":
        names = ["G3", "I3"]
    else:
        modes = MODES if stage == "screen" else MAIN
        names = [family + mode for mode in modes for family in "GI"]
    epochs = args.epochs or (25 if stage in ("screen", "tree25") else 400)
    if args.slot is not None:
        if stage in ("screen", "geo400", "tree25") or args.slot not in range(len(names)):
            parser.error("slot requires a valid probe, core or full model index")
        with parallel.runtime(args.device) as local:
            train(args.root, stage, names[args.slot], 1 if stage == "probe" else epochs,
                  torch.device(local), args.pairs, not args.no_recompute, stage == "probe")
        return
    if args.worker:
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
        queue = args.root / stage / (".queue-" + os.environ["MP_QUEUE"])
        queue.mkdir(exist_ok=True)
        # Atomic directory creation on the shared filesystem assigns each model once.
        for name in sorted(names, key=lambda n: (n.startswith("G"), n[1:] in ("fluid","thermal","structural"))):
            try:
                (queue / name).mkdir()
            except FileExistsError:
                continue
            train(args.root, stage, name, 1 if stage == "probe" else epochs,
                  torch.device(args.device), args.pairs, not args.no_recompute, stage == "probe")
        return
    if args.phase != "report":
        run_workers(args, names)
    if stage != "probe" and not args.defer_report:
        report(args.root, stage, names)


if __name__ == "__main__":
    main()
