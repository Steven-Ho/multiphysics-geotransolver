"""Full portable GeoTransolver Base on a native ORI mean field."""
import argparse
import importlib
import json
import math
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
from .native import scores


@torch.no_grad()
def assess(model, x, probe, stats, physics="structural"):
    estimate = model(x)
    prediction = estimate * x.new_tensor(stats["std"]) + x.new_tensor(stats["mean"])
    truth = np.load(probe / f"{physics}-mean.npy", mmap_mode="r")
    pred = parallel.gather_fluid(prediction, len(truth))
    if not parallel.primary():
        return None
    pred = pred.cpu().numpy()
    if physics == "fluid":
        return {row["field"]: {key: row[key] for key in ("nodes", "mae", "rmse", "relative_l2")}
                for row in scores("GeoTransolver Base", "ORI_mean", "full", truth, pred)}
    if physics == "thermal":
        valid = np.isfinite(truth[:, 0])
        t, p = truth[valid, 0].astype(float), pred[valid, 0].astype(float)
        if not len(t) or not np.isfinite(p).all():
            raise ValueError("Invalid thermal score inputs")
        error = p - t
        norm = np.linalg.norm(t)
        return {"Temperature": dict(nodes=len(t), mae=abs(error).mean(),
                                    rmse=np.sqrt(np.mean(error**2)),
                                    relative_l2=np.linalg.norm(error)/norm if norm else None)}
    xyz = np.load(probe / "structural-xyz.npy", mmap_mode="r")
    fields = {}
    for i, name in enumerate(("S_eqv", "EPEL_eqv")):
        valid = np.isfinite(truth[:, i])
        t, p = truth[valid, i].astype(float), pred[valid, i].astype(float)
        if not np.isfinite(p).all():
            raise ValueError(f"Nonfinite {name} prediction")
        e = p-t
        k = max(1, round(.01*len(t)))
        hi_t, hi_p = np.argpartition(t, -k)[-k:], np.argpartition(p, -k)[-k:]
        ids = np.flatnonzero(valid)
        fields[name] = dict(nodes=len(t), relative_l2=np.linalg.norm(e)/np.linalg.norm(t),
                            mae=abs(e).mean(), rmse=np.sqrt(np.mean(e**2)),
                            top1_bias=e[hi_t].mean(), top1_mae=abs(e[hi_t]).mean(),
                            top1_overlap=np.intersect1d(hi_t, hi_p).size/k,
                            reference_p99=np.quantile(t, .99), predicted_p99=np.quantile(p, .99),
                            reference_peak=t.max(), predicted_peak=p.max(),
                            peak_distance_mm=1000*np.linalg.norm(
                                xyz[ids[t.argmax()]]-xyz[ids[p.argmax()]]))
    return fields


def run(root, probe, output, source, device, steps, training=False, physics="structural"):
    os.environ.setdefault("TURBINE_GEO_CACHE_DIR", str((output / "neighbors").resolve()))
    condition, batches, prepared = local_data(root, probe, device, (physics,))
    x, _, target, keep, count = batches[physics]
    count_nodes = prepared["counts"][physics]["nodes"]
    torch.manual_seed(42)
    model = LegacyGeoDomain(x.shape[1], target.shape[1], root=source, global_dim=len(condition),
                            width=128, heads=8, slices=64, depth=4).to(device)
    for module in model.modules():
        module.node_chunk_size = 32768
    if parallel.active():
        domain = importlib.import_module("geotransolver2.domain_parallel").Domain(parallel.size())
        domain.attach(model)
        spec = json.loads((root / "manifest.json").read_text())["config"]["schema"]
        xyz = torch.as_tensor(np.load(probe / f"{physics}-xyz.npy"), device=device, dtype=torch.float32)
        domain.full_xyz = (xyz - x.new_tensor(spec["origin"])) / spec["length_scale"]
        torch.testing.assert_close(domain.select(domain.full_xyz), x[:, :3])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    rows = []
    metrics = {}
    start_step = 0
    horizon = 6000
    warmup = 100
    path = output / "last.pt"
    if training:
        stats = json.loads((root / "manifest.json").read_text())["stats"][physics]
        if path.exists():
            saved = torch.load(path, map_location=device, weights_only=True)
            if saved["ranks"] != parallel.size() or saved["horizon"] != horizon or saved.get("physics", "structural") != physics:
                raise ValueError("Resume requires the same domain, rank count and schedule")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            rows, metrics, start_step = saved["rows"], saved["metrics"], saved["step"]
            del saved
    for step in range(start_step, steps):
        if training:
            scale = ((step+1)/warmup if step < warmup else
                     (1+math.cos(math.pi*(step-warmup)/(horizon-warmup)))/2)
            optimizer.param_groups[0]["lr"] = .001*scale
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
        if training:
            done = step+1
            rows[-1]["lr"] = optimizer.param_groups[0]["lr"]
            milestone = done in (100, 400, 1000, 2000, 4000, 6000) or done == steps
            if milestone:
                model.eval()
                fields = assess(model, x, probe, stats, physics)
                model.train()
                if parallel.primary():
                    metrics[str(done)] = {
                        field: {key: value.item() if isinstance(value, np.generic) else value
                                for key, value in values.items()}
                        for field, values in fields.items()
                    }
            if parallel.primary():
                if done == 1 or done % 25 == 0 or milestone:
                    print(rows[-1], flush=True)
                if done % 100 == 0 or milestone:
                    temporary = output / "last.tmp"
                    if milestone:
                        torch.save(model.state_dict(), output / f"step-{done}.pt")
                    torch.save(dict(step=done, ranks=parallel.size(), horizon=horizon, physics=physics,
                                    model=model.state_dict(), optimizer=optimizer.state_dict(),
                                    rows=rows, metrics=metrics), temporary)
                    temporary.replace(path)
                    write_json(output / "training.json", dict(
                        model="GeoTransolver Base", physics=physics, ranks=parallel.size(),
                        parameters=sum(p.numel() for p in model.parameters()),
                        schedule_steps=horizon, warmup_steps=warmup, updates=done,
                        steps=rows, metrics=metrics))
            continue
        if parallel.primary():
            print(rows[-1], flush=True)
            steady = median(row["seconds"] for row in rows[2:]) if len(rows)>2 else None
            write_json(output / "probe.json", dict(
                physics=physics, ranks=parallel.size(), nodes=int(count_nodes),
                parameters=sum(p.numel() for p in model.parameters()), steps=rows,
                steady_seconds=steady, estimated_4000_gpu_hours=(
                    steady*4000*parallel.size()/3600 if steady is not None else None)))


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "probe", "output", "source"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=7)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--physics", choices=("fluid", "thermal", "structural"), default="structural")
    args = parser.parse_args()
    if args.steps < 1 or (args.train and args.steps > 6000):
        parser.error("Invalid number of updates")
    with parallel.runtime(args.device) as device:
        if torch.device(device).type == "cuda" and parallel.size() != 8:
            raise ValueError("Expected eight GPU ranks")
        run(args.root, args.probe, args.output, args.source, torch.device(device), args.steps, args.train, args.physics)


if __name__ == "__main__":
    main()
