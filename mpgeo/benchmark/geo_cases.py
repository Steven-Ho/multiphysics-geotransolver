"""Train full GeoTransolver on ORI cases with a sharded native domain."""
import argparse
from functools import wraps
import importlib
import json
import math
import os
from pathlib import Path
import socket
from time import perf_counter

import h5py
import numpy as np
import torch
import torch.distributed as dist

from .. import parallel
from ..__main__ import write_json
from ..data_th import DOMAINS, FLUID, discover, positions, sampled_domain, structure
from ..legacy_geo import LegacyGeoDomain


def prepare(root, mean, out, raw):
    manifest = json.loads((root / "manifest.json").read_text())
    expected = {f"case{i:03d}" for i in range(1, 8)}
    conditions, counts = {}, {}
    reference_ids = None
    for geo, case, cgns, dpf, condition in discover(raw):
        if geo != "ORI" or case not in expected:
            continue
        conditions[case] = np.asarray(condition).tolist()
        counts[case] = {}
        for domain in DOMAINS:
            reference = np.load(mean / f"{domain}-xyz.npy", mmap_mode="r")
            if domain == "structural":
                xyz, ids, y = structure(dpf, np.random.default_rng(42), None)
                order = np.argsort(ids)
                xyz, ids, y = xyz[order], ids[order], y[order]
                if reference_ids is None:
                    reference_ids = ids
                np.testing.assert_array_equal(ids, reference_ids)
            else:
                zone_name = "HPT_S1" if domain == "fluid" else "HPT_S1_Solid"
                with h5py.File(cgns) as f:
                    zone = f[f"Base/{zone_name}"]
                    xyz = positions(zone)
                    xyz, roles, y = sampled_domain(zone, xyz, np.arange(len(xyz)),
                                                    FLUID if domain == "fluid" else ("Temperature",),
                                                    use_faces=True)
                np.testing.assert_array_equal(roles, np.load(mean / f"{domain}-features.npy", mmap_mode="r"))
            np.testing.assert_array_equal(xyz, reference)
            counts[case][domain] = np.isfinite(y).sum(0).tolist()
            np.save(out / f"{case}-{domain}.npy", y.astype(np.float32))
        print(case, counts[case], flush=True)
    if set(conditions) != expected:
        raise ValueError(f"Missing ORI cases: {sorted(expected-set(conditions))}")
    write_json(out / "cases.json", dict(conditions=conditions, counts=counts,
                                       schema=manifest["config"]["schema"],
                                       stats=manifest["stats"]))


def field_metrics(truth, pred, fields, response=False):
    rows = {}
    columns = list(enumerate(fields))
    if fields == list(FLUID):
        columns.append((slice(3), "Velocity"))
    for key, name in columns:
        t, p = truth[:, key], pred[:, key]
        valid = np.isfinite(t) & np.isfinite(p)
        if t.ndim == 2:
            valid = valid.all(1)
        if not valid.any():
            continue
        t, p = t[valid].astype(float), p[valid].astype(float)
        error = p-t
        error = np.linalg.norm(error, axis=1) if t.ndim == 2 else abs(error)
        tnorm, pnorm = np.linalg.norm(t), np.linalg.norm(p)
        row = dict(nodes=len(t), relative_l2=float(np.linalg.norm(error)/tnorm) if tnorm else None,
                   mae=float(error.mean()), rmse=float(np.sqrt(np.mean(error**2))))
        if response:
            row.update(amplitude_ratio=float(pnorm/tnorm) if tnorm else None,
                       cosine=float(np.sum(t*p)/(tnorm*pnorm)) if tnorm and pnorm else None)
        rows[name] = row
    return rows


def pressure_range(conditions, cases):
    ordered = sorted(conditions)
    values = np.array([conditions[case] for case in ordered], dtype=float)
    fixed = np.delete(values, 2, axis=1)
    if not np.isfinite(values).all() or not np.allclose(fixed, fixed[0], rtol=1e-7, atol=1e-9):
        raise ValueError("The response experiment requires all non-backpressure conditions to match")
    pressures = [float(conditions[case][2]) for case in cases]
    span = max(pressures) - min(pressures)
    if span <= 0 or len(set(pressures)) != len(cases):
        raise ValueError("Training requires distinct backpressures")
    return min(pressures), span


def residual_std(labels, cases, fallback):
    moments = []
    for case in cases:
        values, valid, _ = labels[case]
        v = torch.where(valid, values, 0).double()
        moments.append(torch.stack((valid.sum(0), v.sum(0), v.square().sum(0))))
    count, total, squares = parallel.sum_replicated(torch.stack(moments).sum(0))
    safe_count = count.clamp_min(1)
    variance = (squares/safe_count - (total/safe_count).square()).clamp_min(0)
    scale = variance.sqrt().to(fallback)
    return torch.where(scale > fallback*1e-7, scale, fallback)


SPATIAL_MODES = ("pod-spatial", "linear-spatial")


def temperature_export_complete(path, nodes):
    try:
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        return values.shape == (nodes, 1) and values.dtype == np.float32 and np.isfinite(values).all()
    except (OSError, ValueError, EOFError):
        return False


def trace_export_neighbors(model, log):
    """Trace the vendored disk lookup and writes for this export process."""
    def instrument(method, action):
        @wraps(method)
        def traced(key, *args, **kwargs):
            start = perf_counter()
            log(f"neighbor cache {action} start key={key}")
            result = method(key, *args, **kwargs)
            status = (result[1] or "miss") if action == "lookup" else "saved"
            log(f"neighbor cache {action} {status} key={key} seconds={perf_counter()-start:.2f}")
            return result
        return traced

    for module in model.modules():
        cache = getattr(module, "index_cache", None)
        if cache is not None:
            cache.get = instrument(cache.get, "lookup")
            cache.put = instrument(cache.put, "write")


def train(mean, out, source, physics, device, epochs, mode="direct", data=None, *, diagnostic=None, fit_pair=None, output_pressure=False, export_temperature=None):
    if export_temperature is not None and (mode != "direct" or physics not in ("fluid", "thermal")):
        raise ValueError("Temperature export expects a direct fluid or thermal checkpoint")
    spatial = mode in SPATIAL_MODES
    if spatial and physics != "structural":
        raise ValueError("Spatial residual modes require the structural domain")
    data = out if data is None else data
    cache = out / physics if mode == "direct" else out / mode / physics
    if (fit_pair or output_pressure) and not spatial:
        raise ValueError("The two-case fit requires a structural spatial residual mode")
    if output_pressure and not fit_pair:
        raise ValueError("Output pressure conditioning requires a two-case fit directory")
    if diagnostic and fit_pair:
        cache = fit_pair / ("output-pressure" if output_pressure else "global-token")
    if fit_pair and not diagnostic:
        raise ValueError("Provide --diagnostic for the two-case fit report")
    cache.mkdir(exist_ok=True, parents=True)
    os.environ.setdefault("TURBINE_GEO_CACHE_DIR", str((cache / "neighbors").resolve()))
    meta = json.loads((data / "cases.json").read_text())
    spec, stats = meta["schema"], meta["stats"][physics]

    def tensor(a):
        return torch.as_tensor(np.array(a, dtype=np.float32, copy=True), device=device)

    xyz = tensor(np.load(mean / f"{physics}-xyz.npy", mmap_mode="r"))
    xyz = (xyz - xyz.new_tensor(spec["origin"])) / spec["length_scale"]
    shard = parallel.shard(len(xyz))
    roles = tensor(np.load(mean / f"{physics}-features.npy", mmap_mode="r")[shard])
    base = torch.cat((xyz[shard], roles), dim=1)
    conditions = {name: tensor(c)/xyz.new_tensor(spec["condition_scales"])
                  for name, c in meta["conditions"].items()}
    cases = [f"case{i:03d}" for i in range(1, 6)]
    anchor = "case002"
    pressure_delta = None
    if mode != "direct":
        low, span = pressure_range(meta["conditions"], cases)
        pressures = {case: float(c[2]) for case, c in meta["conditions"].items()}
        conditions = {case: tensor([(p-low)/span]) for case, p in pressures.items()}
        pressure_delta = {case: (p-pressures[anchor])/span for case, p in pressures.items()}
    fields = spec["fields"][physics]
    torch.manual_seed(42)
    model = LegacyGeoDomain(base.shape[1]+len(next(iter(conditions.values()))), len(fields)*(2 if output_pressure else 1),
                            root=source, global_dim=len(next(iter(conditions.values()))),
                            width=128, heads=8, slices=64, depth=4).to(device)
    for module in model.modules():
        module.node_chunk_size = 32768
    if parallel.active():
        domain = importlib.import_module("geotransolver2.domain_parallel").Domain(parallel.size())
        domain.attach(model)
        domain.full_xyz = xyz
        torch.testing.assert_close(domain.select(xyz), base[:, :3])
    mu, sigma = tensor(stats["mean"]), tensor(stats["std"])
    label_paths = {case: data / f"{case}-{physics}.npy" for case in conditions}
    if export_temperature is not None:
        state = torch.load(cache / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        model.eval()
        column = fields.index("Temperature")
        trace = os.environ.get("MP_FLOW_HEAT_TRACE") == "1"
        rank = dist.get_rank() if parallel.active() else 0
        host = socket.gethostname()

        def log(message):
            if trace:
                print(f"[{physics} rank={rank} host={host}] {message}", flush=True)

        if trace:
            log(f"cache_dir={os.environ['TURBINE_GEO_CACHE_DIR']}")
            trace_export_neighbors(model, log)
        if parallel.primary():
            print(f"Exporting {physics} temperatures using {parallel.size()} ranks", flush=True)
        with torch.no_grad():
            for case in sorted(conditions):
                path = export_temperature / f"{case}-{physics}-pred.npy"
                complete = torch.tensor(
                    [parallel.primary() and temperature_export_complete(path, len(xyz))],
                    device=device, dtype=torch.int32,
                )
                if parallel.active():
                    dist.broadcast(complete, src=0)
                if complete.item():
                    if parallel.primary():
                        print(f"{physics} {case}: reusing existing export", flush=True)
                    continue
                started = perf_counter()
                if parallel.primary():
                    print(f"{physics} {case}: inference started", flush=True)
                features = torch.cat((base, conditions[case].expand(len(base), -1)), dim=1)
                log(f"{case}: forward start")
                local = model(features)[:, column:column+1]*sigma[column]+mu[column]
                if trace and xyz.is_cuda:
                    torch.cuda.synchronize(xyz.device)
                log(f"{case}: forward done; gather start")
                full = parallel.gather_fluid(local, len(xyz))
                if trace and xyz.is_cuda:
                    torch.cuda.synchronize(xyz.device)
                log(f"{case}: gather done")
                if parallel.primary():
                    values = full.cpu().numpy()
                    if not np.isfinite(values).all():
                        raise ValueError(f"Nonfinite {physics} temperature for {case}")
                    tmp = path.with_suffix(".tmp")
                    with tmp.open("wb") as file:
                        np.save(file, values)
                    tmp.replace(path)
                    print(f"{physics} {case}: saved in {perf_counter()-started:.1f} s", flush=True)
        if parallel.primary():
            write_json(export_temperature / f"{physics}-export.json",
                       dict(checkpoint=str(cache / "best.pt"), epoch=state["epoch"], ranks=parallel.size()))
        return
    ref = None
    if mode == "mean-residual":
        ref = tensor(np.load(mean / f"{physics}-mean.npy", mmap_mode="r")[shard])
    elif mode == "anchor-residual":
        ref = tensor(np.load(label_paths[anchor], mmap_mode="r")[shard])
        cases.remove(anchor)
    spatial_refs = {}
    if spatial:
        cases = json.loads((out / "spatial.json").read_text())["train_cases"]
        if fit_pair:
            cases = [cases[0], cases[-1]]
        for name in [*(f"loo-{case}" for case in cases), anchor, "case006", "case007"]:
            spatial_refs[name] = tensor(np.load(out / mode / f"{name}.npy", mmap_mode="r")[shard])
    labels = {}
    for case, path in label_paths.items():
        if spatial and case not in cases:
            continue
        reference = spatial_refs[f"loo-{case}"] if spatial and case in cases else ref
        y = tensor(np.load(path, mmap_mode="r")[shard])
        if reference is None:
            valid = torch.isfinite(y)
            labels[case] = (torch.where(valid, (y-mu)/sigma, 0), valid,
                            tensor(meta["counts"][case][physics]))
        else:
            valid = torch.isfinite(y) & torch.isfinite(reference)
            labels[case] = (torch.where(valid, y-reference, 0), valid,
                            parallel.sum_replicated(valid.sum(0)).to(xyz))
    if ref is not None or spatial:
        sigma = residual_std(labels, cases, sigma)
        labels = {case: (y/sigma, valid, count) for case, (y, valid, count) in labels.items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    total_steps = epochs * len(cases)
    warmup = min(100, max(1, total_steps//20))

    def raw_prediction(condition_case):
        condition = conditions[condition_case]
        result = model(torch.cat((base, condition.expand(len(base), -1)), dim=1))
        if output_pressure:
            offset, slope = result.chunk(2, dim=-1)
            return offset + (2*condition[0]-1)*slope
        return result

    def predict(case, condition_case=None):
        if mode == "anchor-residual" and case == anchor:
            return torch.zeros_like(labels[case][0])
        prediction = raw_prediction(case if condition_case is None else condition_case)
        return prediction*pressure_delta[case] if mode == "anchor-residual" else prediction

    @torch.no_grad()
    def diagnostics():
        model.eval()
        rows = {}
        for case in cases:
            target, valid, _ = labels[case]

            def gather(value):
                full = parallel.gather_fluid(torch.where(valid, value, torch.nan), len(xyz))
                return full.cpu().numpy() if parallel.primary() else None

            expected = gather(target*sigma)
            inputs = {}
            for condition_case in cases:
                residual_prediction = gather(predict(case, condition_case)*sigma)
                raw = gather(raw_prediction(condition_case)*sigma) if mode == "anchor-residual" else None
                if parallel.primary():
                    inputs[condition_case] = (residual_prediction, raw)
            if parallel.primary():
                correct, raw_correct = inputs[case]
                rows[case] = {}
                for condition_case, (prediction, raw) in inputs.items():
                    entry = dict(residual_fit=field_metrics(expected, prediction, fields, True),
                                 change_from_correct=field_metrics(expected, expected+(prediction-correct), fields))
                    if raw is not None:
                        entry["before_anchor_multiplier"] = field_metrics(
                            expected/pressure_delta[case], raw, fields, True)
                    rows[case][condition_case] = entry
        return rows

    def loss_for(case, pred):
        target, valid, count = labels[case]
        normal = count > 0
        return (torch.where(valid, pred-target, 0).square().sum(0)[normal]/count[normal]).mean()

    if diagnostic and not fit_pair:
        reports = {}
        for name in ("best", "last"):
            state = torch.load(cache / f"{name}.pt", map_location=device, weights_only=True)
            model.load_state_dict(state["model"])
            reports[name] = dict(epoch=state["epoch"], cases=diagnostics())
        if parallel.primary():
            write_json(diagnostic, dict(mode=mode, reports=reports))
        return

    if spatial:
        val_truth = tensor(np.load(label_paths["case006"], mmap_mode="r")[shard])
        anchor_truth = tensor(np.load(label_paths[anchor], mmap_mode="r")[shard])
        column = fields.index("S_eqv")
        target = (val_truth - anchor_truth)[:, column]
        residual = target - (spatial_refs["case006"] - spatial_refs[anchor])[:, column]
        valid_response = torch.isfinite(residual)
        response_energy = parallel.sum_replicated(target[valid_response].double().square().sum())
        if response_energy <= 0:
            raise ValueError("Validation stress response has zero energy")

    def validation_score():
        if not spatial:
            return parallel.sum_replicated(loss_for("case006", predict("case006"))).item(), 1.
        correction = ((predict("case006") - predict(anchor))*sigma)[:, column]
        error = residual[valid_response].double()
        delta = correction[valid_response].double()
        weights = (0., .25, .5, 1.)
        energies = torch.stack([(error - w*delta).square().sum() for w in weights])
        scores = (parallel.sum_replicated(energies)/response_energy).sqrt().tolist()
        if not all(map(math.isfinite, scores)):
            raise ValueError("Nonfinite spatial validation scores")
        return min(zip(scores, weights))

    def save(name, value):
        p = cache / name
        tmp = p.with_suffix(".tmp")
        torch.save(value, tmp)
        tmp.replace(p)

    best = float("inf")
    history = []
    start_epoch = 0
    settings = dict(physics=physics, ranks=parallel.size(), epochs=epochs)
    if mode != "direct":
        settings.update(mode=mode, train_cases=cases, residual_scale=sigma.tolist())
    if fit_pair:
        settings["output_pressure"] = output_pressure
    prepared_checkpoint = cache / "last.pt"
    if prepared_checkpoint.exists():
        state = torch.load(prepared_checkpoint, map_location=device, weights_only=True)
        if state["settings"] != settings:
            raise ValueError("Resume requires the same domain, ranks and epoch budget")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best, start_epoch = state["history"], state["best"], state["epoch"]
        del state
    for epoch in range(start_epoch, epochs):
        begin = perf_counter()
        model.train()
        costs = []
        for index, case_idx in enumerate(np.random.default_rng(42+epoch).permutation(len(cases))):
            case = cases[case_idx]
            step = epoch*len(cases)+index
            factor = ((step+1)/warmup if step < warmup else
                      (1+math.cos(math.pi*(step-warmup)/max(1,total_steps-warmup)))/2)
            optimizer.param_groups[0]["lr"] = .001*factor
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(case, predict(case))
            loss.backward()
            parallel.synchronize_gradients(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            costs.append(parallel.sum_replicated(loss.detach()).item())
        model.eval()
        with torch.no_grad():
            val, strength = validation_score()
        if not math.isfinite(val):
            raise ValueError("Nonfinite validation score")
        timing = xyz.new_tensor(perf_counter()-begin)
        if parallel.active():
            dist.all_reduce(timing, op=dist.ReduceOp.MAX)
        elapsed = timing.item()
        history.append(dict(epoch=epoch+1, updates=(epoch+1)*len(cases), train=float(np.mean(costs)),
                            validation=val, seconds=elapsed))
        if spatial:
            history[-1]["residual_strength"] = strength
        if parallel.primary():
            print(history[-1], flush=True)
            if val < best:
                best = val
                save("best.pt", dict(model=model.state_dict(), epoch=epoch+1, validation=val,
                                     residual_strength=strength))
            save("last.pt", dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                 settings=settings, epoch=epoch+1, history=history, best=best))
            write_json(cache / "history.json", history)
    if parallel.active():
        dist.barrier()
    best_state = torch.load(cache / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(best_state["model"])
    model.eval()
    if fit_pair:
        best_diagnostics = diagnostics()
        last_state = torch.load(cache / "last.pt", map_location=device, weights_only=True)
        model.load_state_dict(last_state["model"])
        last_diagnostics = diagnostics()
        del last_state
        model.load_state_dict(best_state["model"])
        if parallel.primary():
            write_json(diagnostic, dict(mode=mode, output_pressure=output_pressure,
                                       best=dict(epoch=best_state["epoch"], cases=best_diagnostics),
                                       last=dict(epoch=epochs, cases=last_diagnostics)))

    predictions = {}
    with torch.no_grad():
        for case in ("case002", "case006", "case007"):
            reference = spatial_refs[case] if spatial else ref
            strength = best_state.get("residual_strength", 1.)
            correction = predict(case)*sigma if strength else torch.zeros_like(reference)
            local = correction*strength+(mu if reference is None else reference)
            defined = torch.ones_like(local, dtype=torch.bool) if reference is None else torch.isfinite(reference)
            if not torch.isfinite(local[defined]).all():
                raise ValueError(f"Nonfinite {case} prediction")
            full = parallel.gather_fluid(local, len(xyz))
            if parallel.primary():
                predictions[case] = full.cpu().numpy()
    peak = parallel.max_allocated(device)
    if not parallel.primary():
        return
    truth = {case: np.load(path, mmap_mode="r") for case, path in label_paths.items()}
    avg = np.load(mean / f"{physics}-mean.npy", mmap_mode="r")
    pressures = {case: meta["conditions"][case][2] for case in conditions}
    sorted_cases = sorted((f"case{i:03d}" for i in range(1, 6)), key=pressures.__getitem__)

    def interpolate(case):
        pressure = pressures[case]
        if pressure < pressures[sorted_cases[0]] or pressure > pressures[sorted_cases[-1]]:
            return None
        for a, b in zip(sorted_cases, sorted_cases[1:]):
            if pressures[a] <= pressure <= pressures[b] and pressures[a] < pressures[b]:
                weight = (pressure-pressures[a])/(pressures[b]-pressures[a])
                return (1-weight)*truth[a]+weight*truth[b]
        return None

    scored = {}
    for case in ("case006", "case007"):
        methods = dict(model=predictions[case], mean=avg, linear=interpolate(case))
        anchors = dict(model=predictions["case002"], mean=avg, linear=truth["case002"])
        if spatial:
            methods["base"] = np.load(out / mode / f"{case}.npy", mmap_mode="r")
            anchors["base"] = np.load(out / mode / f"{anchor}.npy", mmap_mode="r")
        scored[case] = {method: dict(field=field_metrics(truth[case], values, fields),
                                    response_vs_case002=field_metrics(
                                        truth[case]-truth["case002"], values-anchors[method], fields, True))
                        for method, values in methods.items() if values is not None}
    if spatial:
        settings["residual_strength"] = best_state["residual_strength"]
    write_json(cache / "training.json", dict(**settings, best_epoch=best_state["epoch"],
                                            best_validation=best_state["validation"],
                                            peak_bytes=peak, history=history, scores=scored))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "train"))
    for name in ("root", "mean", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--physics", choices=DOMAINS)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--mode", choices=("direct", "mean-residual", "anchor-residual", *SPATIAL_MODES), default="direct")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--diagnostic", type=Path)
    parser.add_argument("--fit-pair", type=Path)
    parser.add_argument("--output-pressure", action="store_true")
    parser.add_argument("--export-temperature", type=Path)
    args = parser.parse_args()
    if args.diagnostic and args.mode == "direct":
        parser.error("--diagnostic requires a residual mode")
    if args.phase == "prepare":
        prepare(args.root, args.mean, args.out, args.raw)
    else:
        with parallel.runtime(args.device) as device:
            train(args.mean, args.out, args.source, args.physics, torch.device(device), args.epochs,
                  args.mode, args.data, diagnostic=args.diagnostic, fit_pair=args.fit_pair,
                  output_pressure=args.output_pressure, export_temperature=args.export_temperature)


if __name__ == "__main__":
    main()
