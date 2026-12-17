"""Train and score independent ORI thermal and structural field baselines."""
import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

from mpgeo.case import fit_stats, objective
from mpgeo.data_th import discover, positions, sampled_domain, structure
from mpgeo.model import Domain
from scripts.ori_flow_reference import ratio


DOMAINS = ("thermal", "structural")
TRAIN = (1, 2, 3, 4, 5)


def case_name(number):
    return f"ORI_case{number:03}.npz"


def load_domain(path, domain, schema):
    with np.load(path) as case:
        ids = case[f"{domain}_id"]
        xyz = case[f"{domain}_xyz"]
        conditions = case["conditions"]
        features = np.column_stack((
            (xyz - schema["origin"]) / schema["length_scale"],
            case[f"{domain}_features"],
            np.broadcast_to(conditions / schema["condition_scales"], (len(ids), len(conditions))),
        ))
        return dict(ids=ids, xyz=xyz, conditions=conditions, features=features,
                    labels=case[f"{domain}_y"])


def train_domain(data, domain, config, stats, device, output):
    torch.manual_seed(config["seed"])
    settings = config["model"]
    example = data[1]
    model = Domain(example["features"].shape[1], example["labels"].shape[1], settings["width"],
                   settings["heads"], settings["slices"][domain], settings["depth"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["training"]["learning_rate"])
    rng = np.random.default_rng(config["seed"])

    def forward(number):
        case = data[number]
        x = torch.as_tensor(case["features"], dtype=torch.float32, device=device)
        return model(x, None)

    def loss_for(number):
        target = torch.as_tensor(data[number]["labels"], dtype=torch.float32, device=device)
        batch = dict(labels={domain: target}, measure={domain: None}, pair=((), ()), flux_labels=None)
        return objective({domain: forward(number)}, batch, stats, config["schema"], {})

    best_loss = float("inf")
    checkpoint = output / f"{domain}_independent_gale.pt"
    for epoch in range(1, config["training"]["epochs"] + 1):
        model.train()
        for number in rng.permutation(TRAIN):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(number)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite {domain} training loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation = loss_for(6).item()
        if not np.isfinite(validation):
            raise ValueError(f"Non-finite {domain} validation loss at epoch {epoch}")
        if validation < best_loss:
            best_loss = validation
            torch.save(dict(model=model.state_dict(), best_epoch=epoch, validation_loss=validation,
                            stats=stats[domain], model_settings=settings), checkpoint)
        print(f"{domain} independent_gale epoch={epoch} val={validation:.7g}", flush=True)

    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    with torch.no_grad():
        values = forward(7).cpu().numpy()
    return values * stats[domain]["std"] + stats[domain]["mean"], state["best_epoch"]


def align(source_ids, values, ids):
    order = np.argsort(source_ids)
    locations = np.searchsorted(source_ids, ids, sorter=order)
    if np.any(locations >= len(source_ids)) or not np.array_equal(source_ids[order[locations]], ids):
        raise ValueError("Reference nodes missing from source data")
    return values[order[locations]]


def raw_snapshots(sources, domain, val, test):
    # Use the union of the two fixed scoring grids. Raw labels are read for training cases only.
    ids = np.union1d(val["ids"], test["ids"])
    fields = []
    for number in TRAIN:
        cgns, dpf, _ = sources[number]
        if domain == "thermal":
            with h5py.File(cgns) as handle:
                zone = handle["Base/HPT_S1_Solid"]
                xyz, _, values = sampled_domain(zone, positions(zone), ids - 1, ("Temperature",))
        else:
            raw_xyz, raw_ids, raw_y = structure(dpf, None, None)
            xyz = align(raw_ids, raw_xyz, ids)
            values = align(raw_ids, raw_y, ids)
        for case in (val, test):
            if not np.array_equal(align(ids, xyz, case["ids"]), case["xyz"]):
                raise ValueError(f"{domain} native coordinates differ in training case{number:03}")
        fields.append(values)
    return ids, np.stack(fields).astype(np.float64)


def pod_predictions(sources, domain, val, test):
    ids, snapshots = raw_snapshots(sources, domain, val, test)
    order = np.argsort([sources[i][2][2] for i in TRAIN])
    pressures = np.array([sources[i][2][2] for i in TRAIN], dtype=np.float64)[order]

    def interpolate(coefficients, case):
        pressure = case["conditions"][2]
        if not pressures[0] <= pressure <= pressures[-1]:
            raise ValueError("Holdout backpressure lies outside the training range")
        return np.array([np.interp(pressure, pressures, column[order]) for column in coefficients.T])

    output = np.full_like(test["labels"], np.nan, dtype=np.float64)
    selected = []
    for field, values in enumerate(snapshots.transpose(2, 0, 1)):
        valid = np.isfinite(values).all(axis=0)
        field_ids = ids[valid]
        values = values[:, valid]
        mean = values.mean(axis=0)
        left, singular, modes = np.linalg.svd(values - mean, full_matrices=False)
        max_rank = np.linalg.matrix_rank(np.diag(singular))
        validation_labels = val["labels"][:, field]
        mask = np.isfinite(validation_labels)
        if not mask.any():
            raise ValueError(f"No valid {domain} validation labels for field {field}")
        val_ids = val["ids"][mask]
        coefficients = left * singular
        val_coefficients = interpolate(coefficients, val)
        rank = min(range(max_rank + 1), key=lambda r: np.square(
            align(field_ids, mean + val_coefficients[:r] @ modes[:r], val_ids)
            - validation_labels[mask]).sum())
        test_coefficients = interpolate(coefficients, test)
        target_mask = np.isfinite(test["labels"][:, field])
        output[target_mask, field] = align(
            field_ids, mean + test_coefficients[:rank] @ modes[:rank], test["ids"][target_mask])
        selected.append(rank)
    return output, selected


def score(rows, name, domain, fields, target, estimate, epoch=None, ranks=None):
    for index, field in enumerate(fields):
        valid = np.isfinite(target[:, index])
        actual = target[valid, index].astype(np.float64)
        predicted = estimate[valid, index].astype(np.float64)
        if not len(actual) or not np.isfinite(predicted).all():
            raise ValueError(f"{name} lacks finite predictions or targets for {domain}/{field}")
        error = predicted - actual
        rows.append(dict(model=name, case="ORI_case007", field=f"{domain}/{field}",
                         nodes=len(actual), mae=np.abs(error).mean(),
                         rmse=np.sqrt(np.square(error).mean()),
                         relative_l2=ratio(np.square(error).sum(), np.square(actual).sum()),
                         peak_absolute_error=(abs(predicted.max() - actual.max()) if domain == "thermal" else None),
                         best_epoch=epoch, pod_rank=None if ranks is None else ranks[index]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Raw Data_TH root")
    parser.add_argument("--mpgeo-run", type=Path, required=True)
    parser.add_argument("--mpgeo-modes", nargs="+", default=["independent"])
    parser.add_argument("--domain", choices=(*DOMAINS, "both"), default="both")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    config = yaml.safe_load(Path(__file__).resolve().parents[1].joinpath("configs/data_th_ori.yaml").read_text())
    config["training"]["epochs"] = args.epochs
    torch.set_num_threads(config["cpu_threads"])
    schema = config["schema"]
    prepared = args.mpgeo_run / "prepared"
    split = json.loads((prepared / "splits.json").read_text())
    expected = dict(train=TRAIN, val=(6,), test=(7,))
    if any(sorted(split[key]) != [case_name(i) for i in numbers] for key, numbers in expected.items()):
        raise ValueError("MPGeo prepared data must use the 2776 ORI split")
    # Match the MPGeo field backbone dimensions used by the reference run.
    reference = yaml.safe_load((args.mpgeo_run / "independent" / "config.yaml").read_text())
    config["model"] = reference["model"]
    paths = {i: prepared / case_name(i) for i in range(1, 8)}
    sources = {int(case.removeprefix("case")): (cgns, dpf, conditions)
               for geometry, case, cgns, dpf, conditions in discover(args.data) if geometry == "ORI"}
    stats = fit_stats([paths[i] for i in TRAIN], schema["fields"])
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for domain in DOMAINS if args.domain == "both" else (args.domain,):
        data = {i: load_domain(path, domain, schema) for i, path in paths.items()}
        if any(not np.array_equal(case["conditions"], sources[i][2]) for i, case in data.items()):
            raise ValueError("Raw and prepared ORI conditions differ")
        test = data[7]
        target = test["labels"]
        fields = schema["fields"][domain]
        pod, ranks = pod_predictions(sources, domain, data[6], test)
        score(rows, "pod", domain, fields, target, pod, ranks=ranks)
        estimate, epoch = train_domain(data, domain, config, stats, args.device, args.output)
        score(rows, "independent_gale", domain, fields, target, estimate, epoch=epoch)
        for mode in args.mpgeo_modes:
            with np.load(args.mpgeo_run / mode / "prediction" / case_name(7)) as pred:
                pred_ids = pred[f"{domain}_id"]
                if not np.array_equal(align(pred_ids, pred[f"{domain}_xyz"], test["ids"]), test["xyz"]):
                    raise ValueError(f"{mode} {domain} coordinates differ on the scoring grid")
                values = align(pred_ids, pred[f"{domain}_prediction"], test["ids"])
            score(rows, f"mpgeo_{mode}", domain, fields, target, values)
    with (args.output / "case007_solid_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
