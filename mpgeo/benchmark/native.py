"""Apply Geo400 checkpoints to the ORI native fluid mesh with global GALE slices."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import torch
import torch.distributed as dist

from .. import parallel
from ..__main__ import write_json
from ..case import load, unscale
from ..data_th import FLUID, discover, positions, sampled_domain
from .data import digest
from .model import Benchmark
from .report import table

MODELS = ("G0", "G1", "G3", "Glocal")
NATIVE = 4911626


def expand(sample, cgns, destination, count=NATIVE):
    with np.load(sample) as source:
        arrays = dict(source)
    with h5py.File(cgns) as h5:
        zone = h5["Base/HPT_S1"]
        xyz = positions(zone)
        if len(xyz) != count:
            raise ValueError(f"Expected {count} ORI nodes, found {len(xyz)}")
        _, features, labels = sampled_domain(zone, xyz, np.arange(count), FLUID, use_faces=True)
    rows = arrays["fluid_id"].astype(np.int64) - 1
    if len(np.unique(rows)) != len(rows) or rows.min() < 0 or rows.max() >= count:
        raise ValueError("Invalid sampled fluid IDs")
    for key, full in (("fluid_xyz", xyz), ("fluid_features", features), ("fluid_y", labels)):
        np.testing.assert_allclose(full[rows], arrays[key], rtol=0, atol=0, err_msg=key)
        arrays[key] = full
    if "fluid_measure" in arrays or "pressure_source" in arrays:
        raise ValueError("Native evaluation requires the original unweighted Geo400 data")
    arrays["interface_f"] = rows[arrays["interface_f"]]
    arrays["fluid_id"] = np.arange(1, count + 1)
    tmp = destination.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(destination)
    return rows


def scores(name, case, group, y, pred):
    if y.shape != pred.shape or not np.isfinite(pred).all():
        raise ValueError(f"Invalid {name} prediction")
    for field, key in [("Velocity", slice(3)), *zip(FLUID, range(len(FLUID)))]:
        t, p = y[:, key], pred[:, key]
        valid = np.isfinite(t)
        if t.ndim == 2:
            valid = valid.all(axis=1)
        if not valid.any():
            raise ValueError(f"No labels for {field}")
        truth = t[valid].astype(np.float64)
        delta = p[valid].astype(np.float64) - truth
        norm = np.linalg.norm(truth)
        error = np.linalg.norm(delta, axis=1) if delta.ndim == 2 else np.abs(delta)
        yield dict(model=name, case=case, evaluation=group, field=field, nodes=len(truth),
                   relative_l2=np.linalg.norm(error)/norm if norm else None,
                   mae=error.mean(), rmse=np.sqrt(np.mean(error**2)))


@torch.no_grad()
def evaluate(root, raw, output, device, count=NATIVE):
    manifest = json.loads((root / "manifest.json").read_text())
    schema, stats = manifest["config"]["schema"], manifest["stats"]
    if tuple(schema["fields"]["fluid"]) != FLUID:
        raise ValueError("Unexpected fluid field order")
    results, timings = [], []
    if parallel.primary():
        output.mkdir(exist_ok=True, parents=True)
        sources = {case: path for geo, case, path, _, _ in discover(raw) if geo == "ORI"}
    for case in ("case006", "case007"):
        filename = f"ORI_{case}.npz"
        sample = root / "prepared" / filename
        native = output / ("native_" + filename)
        if parallel.primary():
            if digest(sample) != manifest["checks"][filename]:
                raise ValueError(f"Modified sample {filename}")
            rows = expand(sample, sources[case], native, count)
            remaining = np.ones(count, dtype=bool)
            remaining[rows] = False
            with np.load(native) as data:
                truth = data["fluid_y"]
            print(case, "native nodes", count, "sampled", len(rows), flush=True)
        if parallel.active():
            dist.barrier()
        batch = load(native, schema, stats, device)
        for name in MODELS:
            directory = root / "geo400" / name
            settings = json.loads((directory / "settings.json").read_text())
            if settings["checks"] != manifest["checks"] or settings["epochs"] != 400:
                raise ValueError(f"Geo400 settings mismatch for {name}")
            state = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
            summary = json.loads((directory / "summary.json").read_text())
            if state["name"] != name or state["epoch"] != summary["best_epoch"]:
                raise ValueError(f"Checkpoint mismatch for {name}")
            model = Benchmark(name, state["width"])
            model.load_state_dict(state["state"], strict=True)
            model.to(device).eval()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            if parallel.active():
                dist.barrier()
            start = perf_counter()
            out = model.group(batch, {d: batch["x"][d] for d in ("fluid", "thermal")})
            full = parallel.gather_fluid(unscale(out, stats, "fluid"), count)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = perf_counter() - start
            peak = parallel.max_allocated(device)
            if parallel.primary():
                y = full.cpu().numpy()
                with np.load(directory / filename) as original:
                    old = original["fluid"]
                results.extend(scores(name, case, "sample_original", truth[rows], old))
                results.extend(scores(name, case, "native_on_sample", truth[rows], y[rows]))
                results.extend(scores(name, case, "native_remaining", truth[remaining], y[remaining]))
                results.extend(scores(name, case, "native_all", truth, y))
                timings.append(dict(model=name, case=case, epoch=state["epoch"], ranks=parallel.size(),
                                    forward_gather_seconds=elapsed, peak_bytes=peak))
                tmp = output / f"{name}_{case}.tmp.npz"
                np.savez(tmp, fluid_id=np.arange(1, count+1), fluid_prediction=y, fields=np.array(FLUID))
                tmp.replace(output / f"{name}_{case}.npz")
                print(name, case, "native velocity relative L2", results[-7]["relative_l2"], flush=True)
            del full, out, model
        del batch
        if parallel.active():
            dist.barrier()
        if parallel.primary():
            native.unlink()
    if parallel.primary():
        table(output / "fields.csv", results)
        table(output / "timing.csv", timings)
        write_json(output / "complete.json", dict(nodes=count, models=MODELS, rows=len(results)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    output = args.root / "geo400_native" / os.environ.get("SLURM_JOB_ID", "local")
    with parallel.runtime(args.device) as device:
        evaluate(args.root, args.raw, output, torch.device(device))


if __name__ == "__main__":
    main()
