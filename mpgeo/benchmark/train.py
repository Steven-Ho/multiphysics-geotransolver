import json
import math
import random
from time import perf_counter

import numpy as np
import torch

from ..__main__ import write_json
from .. import parallel
from ..case import objective, unscale
from .data import read
from .model import Benchmark, match


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def score(model, batch, stats, spec, training):
    prediction = model(batch)
    targets = {d: batch["labels"][d] for d in model.fields}
    penalty = 0.05 if training and model.mode in ("3", "loss") else 0.
    return objective(prediction, dict(batch, labels=targets), stats, spec,
                     {"interface_temperature": penalty})


def read_diagnostics(model, batch, stats, spec, device):
    """Compare one validation pass against dense reads at identical trained weights."""
    def measure():
        model.zero_grad(set_to_none=True)
        sync(device)
        start = perf_counter()
        out = model(batch)
        loss = objective(out, batch, stats, spec, {"interface_temperature": .05})
        sync(device)
        forward = perf_counter() - start
        start = perf_counter()
        loss.backward()
        sync(device)
        backward = perf_counter() - start
        gradient = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
        return {k: v.detach() for k, v in out.items()}, gradient, forward, backward

    def relative(y, ref):
        return ((y - ref).norm() / ref.norm().clamp_min(1e-12)).item()

    approx, grad, forward, backward = measure()
    theta = model.theta
    model.theta = 0.
    exact, reference, _, _ = measure()
    model.theta = theta
    metrics = dict(forward_seconds=forward, backward_seconds=backward,
                   gradient_relative_l2=relative(grad, reference))
    for d, values in approx.items():
        n = len(batch["boundary"][d])
        avg, peak = batch.get("reads", {}).get(d, (n, n))
        metrics[d + "_faces"] = n
        metrics[d + "_avg_reads"] = avg
        metrics[d + "_max_reads"] = peak
        metrics[d + "_normalized_relative_l2"] = relative(values, exact[d])
    model.zero_grad(set_to_none=True)
    return metrics


def train(root, stage, name, epochs, device, pairs, recompute, probe=False, performance_output=None, formal_output=None):
    manifest = json.loads((root / "manifest.json").read_text())
    spec, stats = manifest["config"]["schema"], manifest["stats"]
    performance = performance_output is not None
    sharded_tree = performance or formal_output is not None
    architecture = name.split("-")[0] if sharded_tree else ("I3" if stage == "tree25" else name)
    width, count = match(architecture)
    torch.manual_seed(42)
    rng = random.Random(42)
    model = Benchmark(architecture, width, pairs, recompute).to(device)
    if stage == "tree25":
        index = int(name[1:])
        model.theta = (0., 1., .25, .5, 1., 2.)[index]
        model.cache_tree = index >= 2
    if sharded_tree:
        from .isla_parity import prepare_batch
        from .data import digest

        model.theta = {"T4": 1., "T5": 2.}[name.split("-")[1]]
        model.cache_tree = True
        model.profile_tree = performance
        data = {}
        for phase in (("train", "val") if performance else ("train", "val", "test")):
            data[phase] = []
            for filename in manifest["splits"][phase]:
                path = root / "prepared" / filename
                if digest(path) != manifest["checks"][filename]:
                    raise ValueError(f"Modified case {filename}")
                batch = prepare_batch(path, spec, stats, device)
                batch["name"] = path.stem
                data[phase].append(batch)
    else:
        data = read(root, manifest, device, model.isla)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    run = (performance_output or formal_output or root / stage) / name
    run.mkdir(exist_ok=True, parents=True)
    settings = dict(ranks=parallel.size(), name=name, width=width, pairs=pairs, recompute=recompute, epochs=epochs,
                    checks=manifest["checks"], probe=probe)
    if stage == "tree25" or sharded_tree:
        settings.update(theta=model.theta, cached=model.cache_tree)
    if (run / "settings.json").exists():
        if json.loads((run / "settings.json").read_text()) != settings:
            raise ValueError(f"Changed settings, use a fresh run directory for {name}")
        if (run / "summary.json").exists():
            print(f"Already completed {name}", flush=True)
            return
    if parallel.primary():
        write_json(run / "settings.tmp", settings)
        (run / "settings.tmp").replace(run / "settings.json")
    best = math.inf
    history = []
    steps = epochs * len(data["train"])
    warmup = max(1, round(.05 * steps))
    step = 0
    elapsed = 0.
    if (run / "last.pt").exists():
        saved = torch.load(run / "last.pt", map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history, best, best_epoch = saved["history"], saved["best"], saved["best_epoch"]
        step, elapsed = history[-1]["steps"], history[-1]["seconds"]
        del saved
    sync(device)
    start = perf_counter() - elapsed
    for epoch in range(len(history) + 1, epochs + 1):
        rng.seed(42 + epoch)
        data["train"].sort(key=lambda b: b["name"])
        rng.shuffle(data["train"])
        row = {"epoch": epoch}
        if performance:
            sync(device)
            epoch_start = perf_counter()
            profile = dict(train_forward_seconds=0., backward_seconds=0.,
                           gradient_sync_seconds=0., validation_forward_seconds=0.)
            tree_start = model.tree_build_seconds
        for phase in ("train", "val"):
            training = phase == "train"
            model.train(training)
            losses = []
            for batch in data[phase]:
                if training:
                    step += 1
                    factor = (step / warmup if step <= warmup else
                              .5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
                    optimizer.param_groups[0]["lr"] = .001 * factor
                    optimizer.zero_grad(set_to_none=True)
                if performance:
                    sync(device)
                    mark = perf_counter()
                with torch.set_grad_enabled(training):
                    loss = score(model, batch, stats, spec, training)
                if performance:
                    sync(device)
                    key = "train_forward_seconds" if training else "validation_forward_seconds"
                    profile[key] += perf_counter() - mark
                if not torch.isfinite(loss):
                    raise ValueError(f"Nonfinite loss in {batch['name']}")
                if training:
                    mark = perf_counter()
                    (loss / parallel.size()).backward()
                    if performance:
                        sync(device)
                        profile["backward_seconds"] += perf_counter() - mark
                        mark = perf_counter()
                    parallel.synchronize_gradients(model)
                    if performance:
                        sync(device)
                        profile["gradient_sync_seconds"] += perf_counter() - mark
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                losses.append(loss.item())
                if probe:
                    break
            row[phase] = float(np.mean(losses))
        if performance:
            sync(device)
            profile.update(epoch_seconds=perf_counter() - epoch_start,
                           tree_build_seconds=model.tree_build_seconds-tree_start)
            values = torch.tensor(list(profile.values()), device=device, dtype=torch.float64)
            if parallel.active():
                torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.MAX)
            row.update(zip(profile, values.tolist()))
        row["seconds"] = perf_counter() - start
        row["steps"] = step
        history.append(row)
        if not parallel.primary():
            continue
        print(name, row, flush=True)
        if row["val"] < best:
            best, best_epoch = row["val"], epoch
            torch.save(dict(name=name, width=width, epoch=epoch, state=model.state_dict()),
                       run / "best.tmp")
            (run / "best.tmp").replace(run / "best.pt")
        if formal_output is not None and epoch in (25, 100, 200, 400):
            torch.save(dict(name=name, width=width, epoch=epoch, state=model.state_dict()),
                       run / "milestone.tmp")
            (run / "milestone.tmp").replace(run / f"epoch-{epoch}.pt")
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        history=history, best=best, best_epoch=best_epoch), run / "last.tmp")
        (run / "last.tmp").replace(run / "last.pt")
        write_json(run / "history.json", history)
    if parallel.active():
        torch.distributed.barrier()
    row = history[-1]
    best_epoch = min(history, key=lambda r: r["val"])["epoch"]
    result = dict(ranks=parallel.size(), gpu_hours=parallel.size()*row["seconds"]/3600, name=name, width=width, parameters=count, best_epoch=best_epoch,
                  validation=best, train_seconds=row["seconds"], pairs=pairs, recompute=recompute,
                  peak_bytes=parallel.max_allocated(device))
    if formal_output is not None:
        result.update(theta=model.theta, cached=True, epochs=len(history), updates=row["steps"])
    if performance:
        steady = [row["epoch_seconds"] for row in history[1:]]
        result.update(theta=model.theta, epochs=len(history), updates=row["steps"],
                      cold_epoch_seconds=history[0]["epoch_seconds"],
                      steady_epoch_seconds=sum(steady)/len(steady),
                      timing_ranks="maximum across ranks for each component")
        if parallel.primary():
            write_json(run / "summary.tmp", result)
            (run / "summary.tmp").replace(run / "summary.json")
        return
    model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True)["state"])
    model.eval()
    if stage == "tree25":
        result.update(theta=model.theta, cached=model.cache_tree)
        result.update(read_diagnostics(model, data["val"][0], stats, spec, device))
    if not probe:
        with torch.no_grad():
            for batch in sum(data.values(), []):
                sync(device)
                begin = perf_counter()
                out = model(batch)
                if parallel.active():
                    out["fluid"] = parallel.gather_fluid(out["fluid"], batch["fluid_size"])
                    for domain, (total, _) in batch.get("query_shards", {}).items():
                        out[domain] = parallel.gather_fluid(out[domain], total)
                sync(device)
                if not parallel.primary():
                    continue
                if batch["name"].endswith("007"):
                    result["inference_seconds"] = perf_counter() - begin
                values = {d: unscale(out, stats, d).cpu().numpy() for d in model.fields}
                if not all(np.isfinite(a).all() for a in values.values()):
                    raise ValueError("Nonfinite predictions")
                np.savez(run / (batch["name"] + ".npz"), **values)
    if not parallel.primary():
        return
    write_json(run / "summary.tmp", result)
    (run / "summary.tmp").replace(run / "summary.json")
    print(result, flush=True)
