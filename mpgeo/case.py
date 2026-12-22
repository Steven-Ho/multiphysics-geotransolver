"""Prepared case schema, training-only normalization and field metrics."""
import numpy as np
import torch

from . import parallel
from .data_th import DOMAINS


def fit_stats(paths, fields):
    summary = {domain: np.zeros((3, len(fields[domain]))) for domain in DOMAINS}
    for path in paths:
        with np.load(path) as case:
            for domain in DOMAINS:
                if f"{domain}_y" not in case:
                    continue
                y = case[f"{domain}_y"].astype(np.float64)
                valid = np.isfinite(y)
                y = np.where(valid, y, 0)
                summary[domain] += np.stack((valid.sum(0), y.sum(0), (y ** 2).sum(0)))
    stats = {}
    for domain, (count, total, squares) in summary.items():
        mean = total / count.clip(1)
        std = np.sqrt(np.maximum(0, squares / count.clip(1) - mean**2))
        std[std <= np.maximum(1e-12, np.abs(mean) * 1e-8)] = 1
        stats[domain] = {"mean": mean.tolist(), "std": std.tolist(), "count": count.tolist()}
    return stats


def load(path, spec, stats, device):
    def floating(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    def index(x):
        return torch.as_tensor(x, dtype=torch.long, device=device)

    with np.load(path) as case:
        x, xyz, labels, measure = {}, {}, {}, {}
        conditions = floating(case["conditions"]) / floating(spec["condition_scales"])
        if conditions.ndim != 1 or not torch.isfinite(conditions).all():
            raise ValueError(f"{path}: invalid conditions")
        fluid_xyz = case["fluid_xyz"]
        fluid_shard = parallel.shard(len(fluid_xyz))
        for domain in DOMAINS:
            rows = fluid_shard if domain == "fluid" else slice(None)
            xyz[domain] = floating(fluid_xyz[rows] if domain == "fluid" else case[f"{domain}_xyz"])
            coordinates = (xyz[domain] - floating(spec["origin"])) / spec["length_scale"]
            features = floating(case[f"{domain}_features"][rows])
            x[domain] = torch.cat((coordinates, features, conditions.expand(len(features), -1)), dim=1)
            if not len(features) or not torch.isfinite(x[domain]).all():
                raise ValueError(f"{path}: invalid {domain} features")
            label_key = f"{domain}_y"
            labels[domain] = floating(case[label_key][rows]) if label_key in case else None
            if label_key in case and labels[domain].shape != (len(features), len(spec["fields"][domain])):
                raise ValueError(f"{path}: unexpected {domain} label shape")
            key = f"{domain}_measure"
            measure[domain] = floating(case[key][rows]) if key in case else None
            if measure[domain] is not None and (
                measure[domain].shape != (len(features),)
                or not torch.isfinite(measure[domain]).all() or (measure[domain] <= 0).any()
            ):
                raise ValueError(f"{path}: invalid {domain} measure")

        pair = tuple(index(case[f"interface_{suffix}"]) for suffix in ("f", "t"))
        if pair[0].ndim != 1 or pair[0].shape != pair[1].shape:
            raise ValueError(f"{path}: invalid interface pair")
        for ids, domain in zip(pair, DOMAINS):
            if (ids < 0).any() or (ids >= (len(fluid_xyz) if domain == "fluid" else len(x[domain]))).any():
                raise ValueError(f"{path}: interface indices out of range")
        area = floating(case["interface_area"]) if "interface_area" in case else None
        normals = floating(case["interface_normal"]) if "interface_normal" in case else x["fluid"].new_zeros((len(pair[0]), 3))
        if normals.shape != (len(pair[0]), 3) or not torch.isfinite(normals).all():
            raise ValueError(f"{path}: invalid interface normals")
        if area is not None and (area.shape != pair[0].shape or not torch.isfinite(area).all() or (area <= 0).any()):
            raise ValueError(f"{path}: invalid interface areas")
        interface_xyz = (floating(fluid_xyz[case["interface_f"]]) - floating(spec["origin"])) / spec["length_scale"]
        geometry = torch.cat((interface_xyz, normals,
                              (area / spec["length_scale"]**2 if area is not None
                               else normals.new_zeros(len(normals)))[:, None]), dim=1)
        indices = index(case["temperature_indices"])
        weights = floating(case["temperature_weights"])
        sums = weights.sum(dim=1) if weights.ndim == 2 else weights.new_tensor([-1])
        if (indices.ndim != 2 or indices.shape != weights.shape or len(indices) != len(x["structural"])
                or (indices < 0).any() or (indices >= len(x["thermal"])).any()
                or not torch.isfinite(weights).all() or (weights < 0).any()
                or not ((sums == 0) | torch.isclose(sums, torch.ones_like(sums))).all()):
            raise ValueError(f"{path}: invalid thermal transfer stencil")
        pressure = None
        if "pressure_source" in case:
            source, target = (index(case[f"pressure_{key}"]) for key in ("source", "target"))
            coefficients = floating(case["pressure_coefficients"])
            if (source.ndim != 1 or source.shape != target.shape or coefficients.shape != (len(source), 3)
                    or (source < 0).any() or (source >= len(fluid_xyz)).any()
                    or (target < 0).any() or (target >= len(x["structural"])).any()
                    or not torch.isfinite(coefficients).all()):
                raise ValueError(f"{path}: invalid pressure-to-force operator")
            pressure = source, target, coefficients
        boundary = {}
        if "fluid_boundary" in case:
            for domain in DOMAINS:
                table = floating(case[domain + "_boundary"])
                if (table.ndim != 2 or table.shape[1] != 13 or not len(table)
                        or not torch.isfinite(table).all() or (table[:, 6] <= 0).any()):
                    raise ValueError(f"Invalid {domain} boundary in {path}")
                table[:, :3] = (table[:, :3] - floating(spec["origin"])) / spec["length_scale"]
                table[:, 6] /= spec["length_scale"] ** 2
                boundary[domain] = table
            for side, domain in zip("ft", DOMAINS):
                ids = index(case["boundary_" + side])
                if ids.shape != pair[0].shape or (ids < 0).any() or (ids >= len(boundary[domain])).any():
                    raise ValueError(f"Invalid {domain} interface face indices")
                boundary[side] = ids
        flux = floating(case["interface_heat_flux"]) if "interface_heat_flux" in case else None
        if flux is not None and (area is None or flux.shape != (len(area), 1)):
            raise ValueError(f"{path}: invalid heat flux labels")
    return dict(boundary=boundary, conditions=conditions, x=x, fluid_shard=fluid_shard, fluid_size=len(fluid_xyz), labels=labels, measure=measure, pair=pair, area=area, interface_geometry=geometry,
                temperature_map=(indices, weights), pressure_map=pressure, flux_labels=flux,
                pressure_mean=stats["fluid"]["mean"][3], pressure_scale=stats["fluid"]["std"][3],
                flux_scale=spec.get("flux_scale", 1), force_scale=spec.get("force_scale", 1))


def unscale(prediction, stats, domain):
    array = prediction[domain]
    return array * array.new_tensor(stats[domain]["std"]) + array.new_tensor(stats[domain]["mean"])


def objective(prediction, batch, stats, spec, options):
    losses = []
    for domain, target in batch["labels"].items():
        if target is None:
            continue
        y = prediction[domain]
        valid = torch.isfinite(target)
        scale = y.new_tensor(stats[domain]["std"])
        normalized = (torch.where(valid, target, 0) - y.new_tensor(stats[domain]["mean"])) / scale
        weights = valid if batch["measure"][domain] is None else valid * batch["measure"][domain][:, None]
        count = weights.sum(dim=0)
        error = (weights * (y - normalized).square()).sum(dim=0)
        if parallel.active() and (domain == "fluid" or domain in batch.get("query_shards", {})):
            counts_and_errors = parallel.sum_replicated(torch.stack((count.to(error.dtype), error)))
            count, error = counts_and_errors
        active = count > 0
        if active.any():
            losses.append(options.get(domain, 1) * (error[active] / count[active]).mean())
    f, t = batch["pair"]
    if len(f) and options.get("interface_temperature", 0):
        fluid_temperature = parallel.take_fluid(
            unscale(prediction, stats, "fluid")[:, 4:5], f, batch.get("fluid_shard")
        )[:, 0]
        thermal = unscale(prediction, stats, "thermal")
        if "thermal" in batch.get("query_shards", {}):
            total, selection = batch["query_shards"]["thermal"]
            thermal = parallel.take_fluid(thermal, t, selection)
        else:
            thermal = thermal[t]
        difference = (fluid_temperature - thermal[:, 0]) / spec["temperature_scale"]
        area = batch["area"]
        discrepancy = difference.square()
        losses.append(options["interface_temperature"] * (
            discrepancy.mean() if area is None else (discrepancy * area).sum() / area.sum()
        ))
    flux = batch["flux_labels"]
    if flux is not None and "heat_flux" in prediction:
        keep = torch.isfinite(flux[:, 0])
        if keep.any():
            error = (prediction["heat_flux"][keep] - flux[keep]) / batch["flux_scale"]
            area = batch["area"][keep]
            losses.append(options.get("heat_flux", 1) * (error[:, 0].square() * area).sum() / area.sum())
    if not losses:
        raise ValueError("Case has no active supervision")
    return torch.stack(losses).sum()


def metrics(prediction, batch, stats, spec):
    report = {}
    for domain, target in batch["labels"].items():
        if target is None:
            continue
        result = unscale(prediction, stats, domain)
        for field, y, estimate in zip(spec["fields"][domain], target.T, result.T):
            valid = torch.isfinite(y)
            if valid.any():
                err = (estimate[valid] - y[valid]).double()
                magnitude = y[valid].double()
                measure = batch["measure"][domain]
                weight = torch.ones_like(err) if measure is None else measure[valid].double()
                denominator = (weight * magnitude.square()).sum().sqrt().item()
                report[f"{domain}/{field}"] = {
                    "mae": (err.abs().dot(weight) / weight.sum()).item(),
                    "rmse": ((weight * err.square()).sum() / weight.sum()).sqrt().item(),
                    "relative_l2": (weight * err.square()).sum().sqrt().item() / denominator if denominator else None,
                }
    thermal = batch["labels"]["thermal"]
    if thermal is not None:
        valid = torch.isfinite(thermal[:, 0])
        if valid.any():
            predicted_peak = unscale(prediction, stats, "thermal")[valid, 0].max()
            report["thermal_peak_temperature_error_K"] = (
                predicted_peak - thermal[valid, 0].max()
            ).abs().item()
    f, t = batch["pair"]
    if len(f):
        delta = unscale(prediction, stats, "fluid")[f, 4] - unscale(prediction, stats, "thermal")[t, 0]
        report["interface_temperature_mae_K"] = delta.abs().mean().item()
    report["temperature_map_coverage"] = (batch["temperature_map"][1].sum(dim=1) > 0).float().mean().item()
    if "heat_flux" in prediction:
        fluid = prediction["fluid_power"].double().sum()
        thermal = prediction["thermal_power"].double().sum()
        report["interface_net_power_W"] = (fluid + thermal).item()
    return report
