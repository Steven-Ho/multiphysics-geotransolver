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


def train(root, stage, name, epochs, device, pairs, recompute, probe=False):
    manifest = json.loads((root / "manifest.json").read_text())
    spec, stats = manifest["config"]["schema"], manifest["stats"]
    width, count = match(name)
    torch.manual_seed(42)
    rng = random.Random(42)
    model = Benchmark(name, width, pairs, recompute).to(device)
    data = read(root, manifest, device, model.isla)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    run = root / stage / name
    run.mkdir(exist_ok=True, parents=True)
    settings = dict(ranks=parallel.size(), name=name, width=width, pairs=pairs, recompute=recompute, epochs=epochs,
                    checks=manifest["checks"], probe=probe)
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
                with torch.set_grad_enabled(training):
                    loss = score(model, batch, stats, spec, training)
                if not torch.isfinite(loss):
                    raise ValueError(f"Nonfinite loss in {batch['name']}")
                if training:
                    (loss / parallel.size()).backward()
                    parallel.synchronize_gradients(model)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                losses.append(loss.item())
                if probe:
                    break
            row[phase] = float(np.mean(losses))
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
    model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True)["state"])
    model.eval()
    if not probe:
        with torch.no_grad():
            for batch in sum(data.values(), []):
                sync(device)
                begin = perf_counter()
                out = model(batch)
                if parallel.active():
                    out["fluid"] = parallel.gather_fluid(out["fluid"], batch["fluid_size"])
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
