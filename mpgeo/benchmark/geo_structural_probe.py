"""Full portable GeoTransolver Base on the native structural mean field."""
import argparse
import importlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist

from .. import parallel
from ..__main__ import write_json
from ..legacy_geo import LegacyGeoDomain
from .g0_full_probe import local_data


def run(root, probe, output, source, device, steps):
    os.environ["TURBINE_GEO_CACHE_DIR"] = str((output / "neighbors").resolve())
    condition, batches, _ = local_data(root, probe, device, ("structural",))
    x, _, target, keep, count = batches["structural"]
    torch.manual_seed(42)
    model = LegacyGeoDomain(x.shape[1], target.shape[1], root=source, global_dim=len(condition),
                            width=128, heads=8, slices=64, depth=4).to(device)
    for module in model.modules():
        module.node_chunk_size = 32768
    if parallel.active():
        domain = importlib.import_module("geotransolver2.domain_parallel").Domain(parallel.size())
        domain.attach(model)
        spec = json.loads((root / "manifest.json").read_text())["config"]["schema"]
        xyz = torch.as_tensor(np.load(probe / "structural-xyz.npy"), device=device, dtype=torch.float32)
        domain.full_xyz = (xyz - x.new_tensor(spec["origin"])) / spec["length_scale"]
        torch.testing.assert_close(domain.select(domain.full_xyz), x[:, :3])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    rows = []
    for step in range(steps):
        if parallel.active():
            dist.barrier()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        pred = model(x)
        if not torch.isfinite(pred).all():
            raise ValueError("Nonfinite prediction")
        active = count > 0
        loss = (torch.where(keep, pred-target, 0).square().sum(0)[active]/count[active]).mean()
        loss.backward()
        parallel.synchronize_gradients(model)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timing = torch.tensor(perf_counter()-start, device=device)
        if parallel.active():
            dist.all_reduce(timing, op=dist.ReduceOp.MAX)
        peak = parallel.max_allocated(device)
        score = parallel.sum_replicated(loss.detach()).item()
        rows.append(dict(step=step+1, seconds=timing.item(), peak_bytes=peak, loss=score))
        if parallel.primary():
            print(rows[-1], flush=True)
            steady = median(row["seconds"] for row in rows[2:]) if len(rows)>2 else None
            write_json(output / "probe.json", dict(
                ranks=parallel.size(), nodes=int(json.loads((probe/"prepared.json").read_text())
                                                ["counts"]["structural"]["nodes"]),
                parameters=sum(p.numel() for p in model.parameters()), steps=rows,
                steady_seconds=steady, estimated_4000_gpu_hours=(
                    steady*4000*parallel.size()/3600 if steady is not None else None)))


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "probe", "output", "source"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=7)
    args = parser.parse_args()
    with parallel.runtime(args.device) as device:
        run(args.root, args.probe, args.output, args.source, torch.device(device), args.steps)


if __name__ == "__main__":
    main()
