"""Compare three-domain query sharding with the same single-rank I3 updates."""
import argparse
import json
import os
from pathlib import Path

import torch

from .. import parallel
from ..__main__ import write_json
from ..case import load, objective
from .data import digest
from .model import Benchmark, match
from scipy.spatial import cKDTree

LIMITS = dict(fluid=1e-4, thermal=1e-4, structural=1e-4, loss=1e-5,
              gradient=1e-3, weights=1e-4)


def prepare_batch(path, spec, stats, device):
    batch = load(path, spec, stats, device)
    batch["query_shards"] = {}
    for domain in ("thermal", "structural"):
        size = len(batch["x"][domain])
        selection = parallel.shard(size)
        batch["query_shards"][domain] = (size, selection)
        for key in ("x", "labels", "measure"):
            if batch[key][domain] is not None:
                batch[key][domain] = batch[key][domain][selection]
    indices, weights = batch["temperature_map"]
    _, structural = batch["query_shards"]["structural"]
    batch["temperature_map"] = indices[structural], weights[structural]
    batch["nearest"] = {}
    for domain, query in batch["x"].items():
        centres = batch["boundary"][domain][:, :3].cpu().numpy()
        ids = cKDTree(centres).query(query[:, :3].cpu().numpy())[1]
        batch["nearest"][domain] = torch.as_tensor(ids, device=device)
    return batch


def relative(a, b):
    return ((a.double()-b.double()).norm() / b.double().norm().clamp_min(1e-12)).item()


def run(root, output, theta, reference, device):
    manifest = json.loads((root / "manifest.json").read_text())
    spec, stats = manifest["config"]["schema"], manifest["stats"]
    files = manifest["splits"]["train"][:3]
    signature = dict(theta=theta, checks=manifest["checks"], cases=files)
    expected = None if reference is None else torch.load(reference, map_location="cpu", weights_only=True)
    if expected is not None and expected["signature"] != signature:
        raise ValueError("Reference used a different configuration")
    torch.manual_seed(42)
    model = Benchmark("I3", match("I3")[0]).to(device)
    model.theta, model.cache_tree = theta, True
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    report, snapshots = [], []
    for index, name in enumerate(files):
        path = root / "prepared" / name
        if digest(path) != manifest["checks"][name]:
            raise ValueError(f"Modified case {name}")
        batch = prepare_batch(path, spec, stats, device)
        optimizer.zero_grad(set_to_none=True)
        pred = model(batch)
        loss = objective(pred, batch, stats, spec, {"interface_temperature": .05})
        (loss / parallel.size()).backward()
        parallel.synchronize_gradients(model)
        gradient = torch.cat([p.grad.flatten() for p in model.parameters()])
        before = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        weights = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
        fields = dict(batch["query_shards"], fluid=(batch["fluid_size"], batch["fluid_shard"]))
        gathered = {d: parallel.gather_fluid(y.detach(), fields[d][0]) for d, y in pred.items()}
        if parallel.primary():
            snapshot = {k: v.detach().cpu() for k, v in
                        dict(gathered, loss=loss, gradient=gradient, weights=weights, update=weights-before).items()}
            if not all(v.isfinite().all() for v in snapshot.values()):
                raise ValueError(f"Nonfinite result for {name}")
            if expected is None:
                snapshots.append(snapshot)
            else:
                errors = {key: relative(value, expected["steps"][index][key])
                          for key, value in snapshot.items()}
                report.append(dict(case=name, errors=errors,
                                   passed=all(errors[k] < LIMITS[k] for k in LIMITS)))
            print(name, "loss", loss.item(), report[-1] if report else "", flush=True)
    if parallel.primary():
        if expected is None:
            temporary = output.with_suffix(".tmp")
            torch.save(dict(signature=signature, steps=snapshots), temporary)
            temporary.replace(output)
        else:
            passed = all(row["passed"] for row in report)
            write_json(output, dict(theta=theta, ranks=parallel.size(), limits=LIMITS,
                                    passed=passed, steps=report))
            if not passed:
                raise SystemExit("Numerical thresholds exceeded. See the parity report.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--theta", type=float, choices=(1., 2.), required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    with parallel.runtime(args.device) as device:
        run(args.root, args.output, args.theta, args.reference, torch.device(device))


if __name__ == "__main__":
    main()
