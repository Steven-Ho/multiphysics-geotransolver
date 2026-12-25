"""Prepare structural POD and linear baselines for spatial residual training."""
import argparse
import json

from pathlib import Path

import numpy as np

from ..__main__ import write_json
from .geo_cases import SPATIAL_MODES, pressure_range
from .pod_residual import CASES, NTRAIN, gram, interpolate, pod


ANCHOR = "case002"


def prepare(data, out):
    meta = json.loads((data / "cases.json").read_text())
    pressure_range(meta["conditions"], CASES[:NTRAIN])
    pressures = np.array([meta["conditions"][case][2] for case in CASES])
    members = list(range(NTRAIN))
    ordered = sorted(members, key=lambda i: pressures[i])
    interiors = sorted(ordered[1:-1])
    files = [np.load(data / f"{case}-structural.npy", mmap_mode="r") for case in CASES[:NTRAIN]]
    valid = np.isfinite(files[0])
    if any(a.shape != valid.shape or not np.array_equal(np.isfinite(a), valid) for a in files):
        raise ValueError("Structural training snapshots must share shape and finite masks")
    # Centering any fold of this Gram matrix cancels the shared reference.
    grams = [gram(files + [files[0]]*2, col)[0] for col in range(valid.shape[1])]
    queries = {f"loo-{CASES[i]}": (i, [j for j in members if j != i]) for i in interiors}
    queries.update({CASES[i]: (i, members) for i in (CASES.index(ANCHOR), 5, 6)})
    for mode in SPATIAL_MODES:
        directory = out / mode
        directory.mkdir(parents=True, exist_ok=True)
        for name, (i, fold) in queries.items():
            ids, weights = interpolate(pressures, fold, pressures[i])
            result = np.full(valid.shape, np.nan, dtype=np.float32)
            for column, g in enumerate(grams):
                w = weights
                if mode == "pod-spatial":
                    vectors, _ = pod(g, ids)
                    basis = vectors[:, :2]
                    center = np.full(len(ids), 1/len(ids))
                    w = center + basis @ (basis.T @ (weights-center))
                mask = valid[:, column]
                result[mask, column] = sum(
                    weight * files[j][mask, column].astype(np.float64)
                    for j, weight in zip(ids, w)
                )
            np.save(directory / f"{name}.npy", result)
    write_json(out / "spatial.json", dict(train_cases=[CASES[i] for i in interiors], pod_rank=2,
                                         anchor=ANCHOR, validation="case006", test="case007"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.data, args.out)
