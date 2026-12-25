"""CPU experiment for ORI pressure interpolation with POD coefficient correction."""
import argparse
import json
import math
from pathlib import Path
import tarfile

import numpy as np
import torch

from ..__main__ import write_json
from ..data_th import DOMAINS
from .geo_cases import pressure_range
from .report import table

CASES = tuple(f"case{i:03d}" for i in range(1, 8))
NTRAIN = 5
ANCHOR = 1
VAL = 5
TEST = 6


def gram(files, column, chunk=65536):
    """Accumulate inner products without materializing dense POD modes."""
    result = np.zeros((8, 8))
    nodes = 0
    for start in range(0, len(files[0]), chunk):
        block = np.stack([a[start:start+chunk, column] for a in files]).astype(np.float64)
        valid = np.isfinite(block[:NTRAIN]).all(axis=0)
        block = block[:, valid]
        if not np.isfinite(block[NTRAIN:]).all():
            raise ValueError("A holdout has missing labels on common training nodes")
        mean = block[:NTRAIN].mean(0)
        coordinates = np.vstack((block-mean, mean))
        result += coordinates @ coordinates.T
        nodes += int(valid.sum())
    if not nodes:
        raise ValueError("No common finite training nodes")
    return result, nodes


def pod(gram_matrix, members):
    g = gram_matrix[np.ix_(members, members)]
    center = np.eye(len(members)) - np.full_like(g, 1/len(members))
    eigen, vectors = np.linalg.eigh(center @ g @ center)
    keep = eigen > max(0., eigen[-1])*1e-12
    return vectors[:, keep][:, ::-1], eigen[keep][::-1]


def interpolate(pressures, members, value):
    ids = sorted(members, key=lambda i: pressures[i])
    samples = pressures[ids]
    if not samples[0] <= value <= samples[-1]:
        raise ValueError("POD interpolation requires bracketing pressures")
    right = int(np.clip(np.searchsorted(samples, value), 1, len(samples)-1))
    left = right-1
    alpha = (value-samples[left])/(samples[right]-samples[left])
    w = np.zeros(len(ids))
    w[left], w[right] = 1-alpha, alpha
    return np.asarray(ids), w


def pod_prediction(gram_matrix, pressures, members, value, rank):
    ids, weights = interpolate(pressures, members, value)
    vectors, _ = pod(gram_matrix, ids)
    mean = np.full(len(ids), 1/len(ids))
    basis = vectors[:, :rank]
    w = np.zeros(8)
    w[ids] = mean + basis @ (basis.T @ (weights-mean))
    w[-1] = 1.
    return w


def linear_prediction(pressures, value):
    ids, weights = interpolate(pressures, range(NTRAIN), value)
    w = np.zeros(8)
    w[ids], w[-1] = weights, 1.
    return w


def train_correction(inputs, targets, queries):
    """Learn only the small residual coordinate vector."""
    torch.manual_seed(42)
    x = torch.tensor(inputs[:, None], dtype=torch.float64)
    y = torch.tensor(targets, dtype=torch.float64)
    scale = y.square().mean(0).sqrt().clamp_min(1e-12)
    net = torch.nn.Sequential(torch.nn.Linear(1, 8), torch.nn.Tanh(),
                              torch.nn.Linear(8, y.shape[1])).double()
    torch.nn.init.zeros_(net[-1].weight)
    torch.nn.init.zeros_(net[-1].bias)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.01, weight_decay=.01)
    for _ in range(300):
        optimizer.zero_grad(set_to_none=True)
        loss = (net(x)-y/scale).square().mean()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return (net(torch.tensor(queries[:, None], dtype=torch.float64))*scale).numpy()


def inner(g, a, b):
    return float(a @ g @ b)


def metrics(g, pred, truth, count):
    diff = pred-truth
    squared = max(0., inner(g, diff, diff))
    target_energy = max(0., inner(g, truth, truth))
    pred_energy = max(0., inner(g, pred, pred))
    product = inner(g, pred, truth)
    return dict(nodes=count, error_squared=squared, target_energy=target_energy,
                prediction_energy=pred_energy, inner_product=product)


def finalize(row):
    err, ref, pred = (row[k] for k in ("error_squared", "target_energy", "prediction_energy"))
    row["relative_l2"] = math.sqrt(err/ref) if ref else None
    row["rmse"] = math.sqrt(err/row["nodes"])
    row["amplitude_ratio"] = math.sqrt(pred/ref) if ref else None
    row["cosine"] = max(-1., min(1., row["inner_product"]/math.sqrt(ref*pred))) if ref and pred else None
    return row


def fit_field(g, pressures, nodes):
    unit = np.eye(8)
    anchor, val = unit[ANCHOR]+unit[-1], unit[VAL]+unit[-1]
    mean = unit[-1]
    members = sorted(range(NTRAIN), key=lambda i: pressures[i])
    interiors = members[1:-1]
    vectors, eigen = pod(g, members)
    # Map from orthonormal POD coordinates to implicit combinations of snapshots.
    low, high = pressures[members[0]], pressures[members[-1]]
    normalized = (pressures-low)/(high-low)

    def val_error(predictions):
        residual = (predictions[1]-predictions[0]) - (val-anchor)
        return max(0., inner(g, residual, residual))

    queries = (ANCHOR, VAL, TEST)
    linear = [linear_prediction(pressures, pressures[i]) for i in queries]
    base_candidates = {0: [mean.copy() for _ in queries]}
    corrected_candidates = [(val_error(base_candidates[0]), 0, 0., base_candidates[0])]
    projection = {}
    for rank in range(1, len(eigen)+1):
        modes = np.zeros((8, rank))
        modes[members] = vectors[:, :rank]/np.sqrt(eigen[:rank])
        base = [pod_prediction(g, pressures, members, pressures[i], rank) for i in queries]
        base_candidates[rank] = base
        residuals = []
        for i in interiors:
            fold = [j for j in members if j != i]
            loo = pod_prediction(g, pressures, fold, pressures[i], rank)
            residuals.append((unit[i]+unit[-1]-loo) @ g @ modes)
        corrections = train_correction(normalized[interiors], np.stack(residuals),
                                       normalized[list(queries)]) @ modes.T
        corrected_candidates.extend(
            (val_error(p), rank, weight, p)
            for weight in (0., .25, .5, 1.)
            for p in [[baseline + weight*delta for baseline, delta in zip(base, corrections)]])
        projection[rank] = [mean + modes @ (modes.T @ g @ unit[i]) for i in queries]
    best_rank = min(base_candidates, key=lambda r: (val_error(base_candidates[r]), r))
    _, corrected_rank, strength, best = min(corrected_candidates, key=lambda row: row[:3])
    methods = dict(mean=[mean]*3, linear=linear, pod=base_candidates[best_rank],
                   pod_nn=best, oracle_projection=projection.get(corrected_rank, [mean]*3))
    scores = []
    for name, pred in methods.items():
        for j, case in enumerate((VAL, TEST), 1):
            truth = unit[case]+unit[-1]
            for kind, y, p in (("field", truth, pred[j]), ("response_vs_case002",
                                truth-anchor, pred[j]-pred[0])):
                scores.append(dict(model=name, case=CASES[case], evaluation=kind,
                                   **finalize(metrics(g, p, y, nodes))))
    return scores, dict(pod_rank=best_rank, residual_rank=corrected_rank,
                        residual_strength=strength, loo_cases=[CASES[i] for i in interiors],
                        numerical_rank=len(eigen))


def run(data, output):
    meta = json.loads((data / "cases.json").read_text())
    pressure_range(meta["conditions"], CASES[:NTRAIN])
    pressures = np.asarray([meta["conditions"][case][2] for case in CASES], dtype=float)
    rows, selection = [], []
    for domain in DOMAINS:
        files = [np.load(data / f"{case}-{domain}.npy", mmap_mode="r") for case in CASES]
        if any(a.shape != files[0].shape for a in files):
            raise ValueError(f"{domain} snapshot shapes differ")
        for i, field in enumerate(meta["schema"]["fields"][domain]):
            g, nodes = gram(files, i)
            scores, config = fit_field(g, pressures, nodes)
            rows.extend(dict(domain=domain, field=field, **row) for row in scores)
            selection.append(dict(domain=domain, field=field, **config))
            print(domain, field, config, flush=True)
    velocities = {}
    for row in rows:
        if row["domain"] == "fluid" and row["field"] in ("VelocityX", "VelocityY", "VelocityZ"):
            key = row["model"], row["case"], row["evaluation"]
            velocities.setdefault(key, []).append(row)
    for (method, case, kind), components in velocities.items():
        if len({r["nodes"] for r in components}) != 1:
            raise ValueError("Velocity component masks have different counts")
        total = {k: sum(r[k] for r in components) for k in
                 ("error_squared", "target_energy", "prediction_energy", "inner_product")}
        rows.append(dict(domain="fluid", field="Velocity", model=method, case=case,
                         evaluation=kind, **finalize(dict(nodes=components[0]["nodes"], **total))))
    table(output / "metrics.csv", rows)
    write_json(output / "selection.json", dict(fields=selection))
    archive = output.with_name(output.name+".tar.gz")
    tmp = archive.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as bundle:
        for name in ("metrics.csv", "selection.json"):
            bundle.add(output / name, arcname=name)
    tmp.replace(archive)
    print(f"Return archive: {archive}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.data, args.output)


if __name__ == "__main__":
    main()
