"""Probe G0 on three sharded native ORI mean fields."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import h5py
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from .. import parallel
from ..__main__ import write_json
from ..case import load
from ..data_th import DOMAINS, FLUID, discover, positions, sampled_domain, structure
from .data import digest
from .model import Benchmark, match


def prepare(root, output, raw):
    manifest = json.loads((root / "manifest.json").read_text())
    names = manifest["splits"]["train"]
    sources = {f"ORI_{case}.npz": (cgns, dpf)
               for geometry, case, cgns, dpf, _ in discover(raw) if geometry == "ORI"}
    for name in names:
        if digest(root / "prepared" / name) != manifest["checks"][name]:
            raise ValueError(f"Modified prepared case {name}")
    counts = {}
    for domain in DOMAINS:
        for index, name in enumerate(names):
            cgns, dpf = sources[name]
            if domain == "structural":
                xyz, ids, values = structure(dpf, np.random.default_rng(42), None)
                order = np.argsort(ids)
                xyz, ids, values = xyz[order], ids[order], values[order]
                features = np.empty((len(ids), 0), dtype=np.float32)
            else:
                zone_name = "HPT_S1" if domain == "fluid" else "HPT_S1_Solid"
                with h5py.File(cgns) as handle:
                    zone = handle[f"Base/{zone_name}"]
                    rows = np.arange(len(zone["GridCoordinates/CoordinateX/ data"]))
                    xyz, features, values = sampled_domain(
                        zone, positions(zone), rows, FLUID if domain == "fluid" else ("Temperature",),
                        use_faces=True)
                ids = rows + 1
            if index == 0:
                coordinates, roles, node_ids = xyz, features, ids
                mean = values.astype(np.float64)
            else:
                np.testing.assert_array_equal(ids, node_ids)
                np.testing.assert_array_equal(xyz, coordinates)
                np.testing.assert_array_equal(features, roles)
                mean += values
        mean = (mean / len(names)).astype(np.float32)
        counts[domain] = dict(nodes=len(mean), valid=np.isfinite(mean).sum(axis=0).tolist())
        for key, array in (("xyz", coordinates), ("features", roles), ("mean", mean)):
            np.save(output / f"{domain}-{key}.npy", array)
    write_json(output / "prepared.json", dict(cases=names, counts=counts))
    print(counts, flush=True)


def local_data(root, output, device):
    manifest = json.loads((root / "manifest.json").read_text())
    prepared = json.loads((output / "prepared.json").read_text())
    spec, stats = manifest["config"]["schema"], manifest["stats"]
    case = load(root / "prepared" / prepared["cases"][0], spec, stats, "cpu")
    condition = case["conditions"].to(device)
    batches = {}
    for domain, info in prepared["counts"].items():
        selection = parallel.shard(info["nodes"])

        def tensor(key):
            file = np.load(output / f"{domain}-{key}.npy", mmap_mode="r")
            return torch.as_tensor(file[selection].astype(np.float32), device=device)

        xyz = (tensor("xyz") - condition.new_tensor(spec["origin"])) / spec["length_scale"]
        x = torch.cat((xyz, tensor("features"), condition.expand(len(xyz), -1)), dim=1)
        labels = tensor("mean")
        keep = torch.isfinite(labels)
        target = (torch.where(keep, labels, 0) - x.new_tensor(stats[domain]["mean"]))
        target = target / x.new_tensor(stats[domain]["std"])
        batches[domain] = (x, case["boundary"][domain].to(device), target, keep,
                           x.new_tensor(info["valid"]))
    return condition, batches, prepared


def forward(net, x, surface, condition):
    h, geometry = net.start(x, surface, condition)
    for block in net.blocks:
        def update(nodes, context, layer=block):
            tokens, weights = layer.encode(nodes, context, None, parallel.active())
            return layer.decode(nodes, tokens, weights)

        h = checkpoint(update, h, geometry, use_reentrant=False)
    return net.head(h)


def run(root, output, device, warmup, steps):
    condition, batches, prepared = local_data(root, output, device)
    torch.manual_seed(42)
    width, params = match("G0")
    model = Benchmark("G0", width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    history = []
    for step in range(warmup + steps):
        if parallel.active():
            dist.barrier()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        losses = {}
        # G0 branches are disjoint. Backpropagate each before allocating the next.
        for domain, (x, surface, target, keep, count) in batches.items():
            pred = forward(model.nets[domain], x, surface, condition)
            residual = torch.where(keep, pred-target, 0)
            active = count > 0
            loss = (residual.square().sum(dim=0)[active] / count[active]).mean()
            loss.backward()
            losses[domain] = parallel.sum_replicated(loss.detach()).item()
        parallel.synchronize_gradients(model)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timing = torch.tensor(perf_counter() - start, device=device)
        peak = torch.tensor(torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                            device=device, dtype=torch.int64)
        if parallel.active():
            dist.all_reduce(timing, op=dist.ReduceOp.MAX)
            peaks = [torch.empty_like(peak) for _ in range(parallel.size())]
            dist.all_gather(peaks, peak)
        else:
            peaks = [peak]
        row = dict(step=step+1, warmup=step < warmup, seconds=timing.item(), losses=losses,
                   peak_bytes_by_rank=[p.item() for p in peaks])
        history.append(row)
        if parallel.primary():
            print(row, flush=True)
            steady = median(r["seconds"] for r in history[warmup:]) if step >= warmup else None
            write_json(output / "probe.json", dict(
                **prepared, ranks=parallel.size(), parameters=params, steps=history,
                steady_seconds=steady, estimated_2000_gpu_hours=(
                    steady*2000*parallel.size()/3600 if steady is not None else None)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "run"))
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.root, args.output, args.raw)
    else:
        with parallel.runtime(args.device) as device:
            if torch.device(device).type == "cuda" and parallel.size() != 8:
                raise ValueError("The GPU probe expects eight ranks")
            run(args.root, args.output, torch.device(device), args.warmup, args.steps)


if __name__ == "__main__":
    main()
