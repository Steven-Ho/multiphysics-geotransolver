"""Score native ORI case007 velocity for GeoTransolver, POD, MPGeo and interpolation."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from ori_flow_reference import ratio, select

NATIVE_NODES = 4_911_626


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpgeo-run", type=Path, required=True)
    parser.add_argument("--turbine-root", type=Path, required=True)
    parser.add_argument("--turbine-prepared", type=Path, required=True)
    parser.add_argument("--geo-run", type=Path, required=True)
    parser.add_argument("--mpgeo-modes", nargs="+", default=["independent"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(args.turbine_root.resolve() / "scripts"))
    from evaluate_data_th_pod import SnapshotModel, snapshot_statistics

    manifest = json.loads((args.turbine_prepared / "manifest.json").read_text())
    if manifest["splits"] != {"train": [1, 2, 3, 4, 5], "validation": [6], "test": [7]}:
        raise ValueError("Turbine data must use the 2776 ORI split")
    prepared = args.mpgeo_run / "prepared"
    split = json.loads((prepared / "splits.json").read_text())
    expected = {"train": range(1, 6), "val": [6], "test": [7]}
    if any(sorted(split[key]) != [f"ORI_case{i:03}.npz" for i in cases] for key, cases in expected.items()):
        raise ValueError("MPGeo data must use the 2776 ORI split")

    ids = np.arange(1, NATIVE_NODES + 1)
    turbine_ori = args.turbine_prepared / "ORI"
    xyz = np.load(turbine_ori / "xyz.npy", mmap_mode="r")
    snapshots, pressures = [], []
    for case in range(1, 8):
        snapshot = np.load(turbine_ori / f"case{case:03}.npy", mmap_mode="r")
        with np.load(prepared / f"ORI_case{case:03}.npz") as reference:
            if (not np.array_equal(reference["fluid_id"], ids)
                    or not np.array_equal(reference["fluid_xyz"], xyz)
                    or not np.array_equal(reference["fluid_y"][:, :3], snapshot[:, :3])):
                raise ValueError(f"Native grid or reference velocity differs for ORI case{case:03}")
            pressure = manifest["schemes"]["ORI"]["cases"][str(case)]["conditions"]["outlet_backpressure"]
            if not np.isclose(reference["conditions"][2], pressure, rtol=1e-7, atol=0):
                raise ValueError(f"Backpressure differs for ORI case{case:03}")
            pressures.append(pressure)
        snapshots.append(snapshot)

    pressures = np.asarray(pressures)
    if not np.all((pressures[:5].min() < pressures[5:]) & (pressures[5:] < pressures[:5].max())):
        raise ValueError("Validation and test backpressures must be bracketed by training cases")
    gram, sums, count = snapshot_statistics(snapshots)
    model = SnapshotModel(range(5), pressures, gram, sums, count)
    basis = np.eye(len(snapshots))

    def modal_error(coefficients, target):
        residual = coefficients - basis[target]
        return np.maximum(np.einsum("i,cij,j->c", residual, gram[:3], residual), 0)

    # Select the truncation on case006. The test field never enters the POD fit.
    validation = model.linear(pressures[5])
    rank = min(range(1, len(model.modes) + 1),
               key=lambda r: modal_error(model.project(validation, r), 5).sum())
    energy = gram[:3, 6, 6]
    rows = []

    def record(name, error, pod_rank=None):
        rows.append(dict(model=name, case="ORI_case007", nodes=count, pod_rank=pod_rank,
                         velocity_vector_relative_l2=ratio(error.sum(), energy.sum()),
                         **{f"velocity_{axis}_relative_l2": ratio(e, y)
                            for axis, e, y in zip("xyz", error, energy)}))

    linear = model.linear(pressures[6])
    record("pressure_interpolation", modal_error(linear, 6))
    record("pod", modal_error(model.project(linear, rank), 6), rank)

    def accumulate(node_ids, prediction):
        velocity = prediction[:, :3]
        if velocity.shape != (len(node_ids), 3) or not np.isfinite(velocity).all():
            raise ValueError("Expected finite XYZ predictions at every supplied node")
        return np.square(velocity.astype(np.float64) - snapshots[6][node_ids - 1, :3]).sum(0)

    geo_error = np.zeros(3)
    seen = np.zeros(count, dtype=bool)
    for path in sorted(args.geo_run.glob("ORI_case007_rank*.npz")):
        with np.load(path) as shard:
            if tuple(shard["fields"][:3]) != ("VelocityX", "VelocityY", "VelocityZ"):
                raise ValueError(f"Unexpected velocity component order in {path}")
            owned = shard["original_node_ids"]
            if (owned.ndim != 1 or owned.dtype.kind not in "iu" or np.any(owned < 1)
                    or np.any(owned > count) or len(np.unique(owned)) != len(owned)
                    or np.any(seen[owned - 1])):
                raise ValueError(f"Duplicate or invalid GeoTransolver node IDs in {path}")
            seen[owned - 1] = True
            geo_error += accumulate(owned, shard["prediction"])
    if not seen.all():
        raise ValueError(f"GeoTransolver predictions cover {seen.sum()} of {count} native nodes")
    record("geotransolver", geo_error)

    for mode in args.mpgeo_modes:
        path = args.mpgeo_run / mode / "prediction" / "ORI_case007.npz"
        with np.load(path) as prediction:
            if (len(prediction["fluid_id"]) != count
                    or not np.array_equal(select(prediction, "fluid_xyz", ids), xyz)):
                raise ValueError(f"{mode} does not cover the case007 native grid")
            record(f"mpgeo_{mode}", accumulate(ids, select(prediction, "fluid_prediction", ids)))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
