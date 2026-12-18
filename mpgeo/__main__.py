"""Command-line workflow for preparation, training, inference and FEM handoff."""
import argparse
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
import yaml

from . import parallel
from .case import fit_stats, load, metrics, objective, unscale
from .data_th import DOMAINS, convert, discover
from .model import CoupledModel


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def prepare(config):
    options = config["data"]
    destination = Path(options["prepared"])
    destination.mkdir(parents=True, exist_ok=True)
    selected = set(options["geometries"])
    splits = options["splits"]
    if set(splits) != {"train", "val", "test"} or any(not value for value in splits.values()):
        raise ValueError("Explicit nonempty train, val and test case groups are required")
    groups = {case: name for name, cases in splits.items() for case in cases}
    if len(groups) != sum(map(len, splits.values())):
        raise ValueError("A condition is assigned to multiple splits")
    manifest = {name: [] for name in splits}
    seen = set()
    for geometry, case, cgns, dpf, condition in discover(Path(options["root"])):
        if geometry not in selected or case not in groups:
            continue
        name = f"{geometry}_{case}.npz"
        isla = config.get("model", {}).get("backbone") == "isla"
        arrays = convert(cgns, dpf, condition, options["limits"],
                         np.random.default_rng(config["seed"]), options["mapping_max_distance"],
                         options.get("mapping_neighbors", 4), use_faces=isla)
        if isla:
            from .isla.surface import prepare_surfaces
            prepare_surfaces(cgns, dpf, arrays, options.get("boundary_per_patch"),
                             np.random.default_rng(config["seed"]))
        temp = destination / f"{geometry}_{case}.tmp.npz"
        np.savez(temp, **arrays)
        temp.replace(destination / name)
        manifest[groups[case]].append(name)
        seen.add((geometry, case))
        print(name, {d: len(arrays[f"{d}_xyz"]) for d in DOMAINS},
              "interface", len(arrays["interface_f"]),
              "interface_match", round(arrays["interface_candidate_coverage"], 3),
              "coverage", round((arrays["temperature_weights"].sum(axis=1) > 0).mean(), 3), flush=True)
    missing = {(geometry, case) for geometry in selected for case in groups} - seen
    if missing:
        raise ValueError(f"Missing requested cases: {sorted(missing)}")
    write_json(destination / "splits.json", manifest)


def datasets(config):
    root = Path(config["data"]["prepared"])
    groups = json.loads((root / "splits.json").read_text())
    names = [name for split in ("train", "val", "test") for name in groups[split]]
    if len({(root / name).resolve() for name in names}) != len(names):
        raise ValueError("Duplicate samples across dataset groups")
    return {group: [root / name for name in files] for group, files in groups.items()}


def build_model(backbone="geo", **params):
    if backbone == "isla":
        from .isla.model import MultiPhysicsISLA
        return MultiPhysicsISLA(**params)
    if backbone != "geo":
        raise ValueError(f"Unknown backbone {backbone}")
    return CoupledModel(**params)


def train(config):
    data = datasets(config)
    spec = config["schema"]
    settings = config["training"]
    if not data["train"] or not data["val"] or settings["epochs"] < 1:
        raise ValueError("Training requires train and validation cases and a positive epoch count")
    stats = fit_stats(data["train"], spec["fields"]) if parallel.primary() else None
    if parallel.active():
        objects = [stats]
        dist.broadcast_object_list(objects, src=0)
        stats = objects[0]
    device = settings["device"]
    example = load(data["train"][0], spec, stats, device)
    inputs = {domain: example["x"][domain].shape[1] for domain in DOMAINS}
    outputs = {domain: len(spec["fields"][domain]) for domain in DOMAINS}
    params = {"inputs": inputs, "outputs": outputs, **config["model"]}
    model = build_model(**params).to(device)
    if params.get("backbone") == "isla" and model.coupling in ("independent", "sequential"):
        if config["loss"].get("interface_temperature", 0):
            raise ValueError("Set interface_temperature to zero for I0/I1")
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    del example
    if parallel.primary():
        print(f"Trainable parameters: {trainable}; fluid ranks: {parallel.size()}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
    rng = random.Random(config["seed"])
    run = Path(settings["output"])
    run.mkdir(parents=True, exist_ok=True)
    log_prefix = f"mpgeo {model.coupling}"
    if parallel.primary():
        print(f"{log_prefix} start epochs={settings['epochs']} device={device} "
              f"fluid_domain_ranks={parallel.size()} seed={config['seed']} "
              f"lr={settings['learning_rate']:.4g} output={run}", flush=True)
        print(f"{log_prefix} splits=" + json.dumps({
            split: [path.stem for path in paths] for split, paths in data.items()
        }), flush=True)
    best = float("inf")
    best_epoch = None
    started = perf_counter()
    history = []
    for epoch in range(1, settings["epochs"] + 1):
        epoch_started = perf_counter()
        losses = {}
        for phase in ("train", "val"):
            paths = list(data[phase])
            training = phase == "train"
            model.train(training)
            if training:
                rng.shuffle(paths)
            values = []
            with torch.set_grad_enabled(training):
                for path in paths:
                    batch = load(path, spec, stats, device)
                    loss = objective(model(batch), batch, stats, spec, config["loss"])
                    if not torch.isfinite(loss):
                        raise ValueError(f"Nonfinite objective for {path}")
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                        (loss / parallel.size()).backward()
                        parallel.synchronize_gradients(model)
                        optimizer.step()
                    values.append(loss.item())
            losses[phase] = float(np.mean(values))
        if not parallel.primary():
            continue
        if losses["val"] < best:
            best = losses["val"]
            best_epoch = epoch
            temporary = run / "best.tmp.pt"
            torch.save(dict(model=model.state_dict(), params=params, stats=stats,
                            schema=spec, config=config, epoch=epoch), temporary)
            temporary.replace(run / "best.pt")
        step = epoch * len(data["train"])
        lr = optimizer.param_groups[0]["lr"]
        epoch_wall_seconds = perf_counter() - epoch_started
        history.append(dict(epoch=epoch, **losses, step=step, lr=lr,
                            epoch_wall_seconds=epoch_wall_seconds, best_epoch=best_epoch))
        print(f"{log_prefix} epoch={epoch}/{settings['epochs']} step={step} "
              f"train={losses['train']:.7g} val={losses['val']:.7g} lr={lr:.4g} "
              f"epoch_wall_seconds={epoch_wall_seconds:.3f} "
              f"best_epoch={best_epoch} best_val={best:.7g}", flush=True)
        write_json(run / "history.json", history)
    peak = parallel.max_allocated(device)
    if not parallel.primary():
        return
    summary = dict(
        trainable_parameters=trainable, best_epoch=best_epoch, best_validation_loss=best,
        optimizer_steps=len(data["train"]) * settings["epochs"],
        training_wall_seconds=perf_counter() - started,
        fluid_domain_ranks=parallel.size(), peak_allocated_bytes=peak,
    )
    write_json(run / "summary.json", summary)
    print(f"{log_prefix} complete " + json.dumps(summary), flush=True)


@torch.no_grad()
def predict(config):
    options = config["inference"]
    device = options["device"]
    state = torch.load(options["checkpoint"], map_location=device, weights_only=True)
    spec, stats = state["schema"], state["stats"]
    model = build_model(**state["params"]).to(device).eval()
    output = Path(options["output"])
    output.mkdir(parents=True, exist_ok=True)
    groups = [Path(name) for name in options["cases"]] if options.get("cases") else datasets(config)[options["split"]]
    for path in groups:
        batch = load(path, spec, stats, device)
        predicted = model(batch)
        if parallel.active():
            predicted["fluid"] = parallel.gather_fluid(predicted["fluid"], batch["fluid_size"])
            if not parallel.primary():
                continue
        with np.load(path) as case:
            if parallel.active():
                for name, field in (("labels", "fluid_y"), ("measure", "fluid_measure")):
                    batch[name]["fluid"] = (
                        torch.as_tensor(case[field], device=device, dtype=torch.float32)
                        if field in case else None
                    )
            arrays = {key: case[key] for key in case.files if key.endswith(("_xyz", "_id"))}
            for key in ("temperature_distance", "interface_f", "interface_t", "interface_area", "interface_candidate_coverage"):
                if key in case:
                    arrays[key] = case[key]
        arrays.update({f"{domain}_prediction": unscale(predicted, stats, domain).cpu().numpy()
                       for domain in DOMAINS})
        valid = batch["temperature_map"][1].sum(dim=1) > 0
        mapped = predicted["mapped_temperature"] * stats["thermal"]["std"][0] + stats["thermal"]["mean"][0]
        mapped[~valid] = torch.nan
        arrays["structural_temperature_K"] = mapped.cpu().numpy()
        arrays["temperature_valid"] = valid.cpu().numpy()
        if batch["pressure_map"] is not None and "force" in predicted:
            arrays["structural_force_N"] = predicted["force"].cpu().numpy()
        for key in ("heat_flux", "fluid_power", "thermal_power"):
            if key in predicted:
                arrays[key] = predicted[key].cpu().numpy()
        np.savez(output / f"{path.stem}.npz", **arrays)
        report = metrics(predicted, batch, stats, spec)
        write_json(output / f"{path.stem}.metrics.json", report)
        print(path.stem, "coverage", report["temperature_map_coverage"], flush=True)
    if parallel.primary():
        write_json(output / "schema.json", spec)


def main():
    parser = argparse.ArgumentParser(prog="python -m mpgeo")
    parser.add_argument("command", choices=("prepare", "train", "predict", "fem"))
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.command == "prepare":
        prepare(config)
    elif args.command == "fem":
        from .fem import run
        run(config["fem"])
    else:
        torch.manual_seed(config["seed"])
        torch.set_num_threads(config.get("cpu_threads", 4))
        section = "training" if args.command == "train" else "inference"
        with parallel.runtime(config[section]["device"]) as device:
            config[section]["device"] = device
            {"train": train, "predict": predict}[args.command](config)


if __name__ == "__main__":
    main()
