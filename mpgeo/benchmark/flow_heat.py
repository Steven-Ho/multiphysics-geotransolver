"""Frozen GeoTransolver fluid-to-thermal coupling on a conformal CFX interface."""
import argparse
import json
from pathlib import Path
import tarfile

import h5py
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from ..__main__ import write_json
from ..data_th import discover, positions
from ..isla.surface import triangles
from .geo_cases import field_metrics, pressure_range
from .pod_residual import CASES, NTRAIN, interpolate


ANCHOR = "case002"
SCALES = (0, 1, 4, 16, 64)


def topology(raw, mean, out):
    _, _, cgns, _, _ = next(row for row in discover(raw) if row[:2] == ("ORI", "case001"))
    with h5py.File(cgns) as h5:
        ids, coords = {}, {}
        for domain, name in (("fluid", "HPT_S1"), ("thermal", "HPT_S1_Solid")):
            zone = h5["Base/"+name]
            xyz = positions(zone)
            np.testing.assert_array_equal(xyz, np.load(mean/f"{domain}-xyz.npy", mmap_mode="r"))
            patch, = [k for k in zone["ZoneBC"] if "FSI Interface" in k]
            ids[domain] = np.unique(triangles(zone[patch], len(xyz)))
            coords[domain] = xyz[ids[domain]]
        f, t = coords["fluid"], coords["thermal"]
        distance, nearest = cKDTree(f).query(t, workers=4)
        if len(f) != len(t) or len(np.unique(nearest)) != len(f) or distance.max() > 1e-6:
            raise ValueError("Expected a one-to-one conformal FSI interface")
        zone = h5["Base/HPT_S1_Solid"]
        cells = [obj for obj in zone.values() if isinstance(obj, h5py.Group)
                 and "ElementConnectivity" in obj and int(obj[" data"][0]) == 10]
        if not cells:
            raise ValueError("Missing TETRA_4 thermal connectivity")
        graph = sparse.csr_matrix((len(xyz), len(xyz)), dtype=np.float32)
        for section in cells:
            conn = section["ElementConnectivity/ data"]
            for start in range(0, conn.size, 4_000_000):
                tet = conn[start:start+4_000_000].astype(np.int32).reshape(-1, 4)-1
                if tet.min() < 0 or tet.max() >= len(xyz):
                    raise ValueError("Invalid thermal connectivity")
                a = tet[:, [0, 0, 0, 1, 1, 2]].ravel()
                b = tet[:, [1, 2, 3, 2, 3, 3]].ravel()
                block = sparse.coo_matrix((np.ones(2*len(a), dtype=np.float32),
                                           (np.r_[a, b], np.r_[b, a])), shape=graph.shape).tocsr()
                graph += block
                graph.data.fill(1)
    components, labels = sparse.csgraph.connected_components(graph, directed=False)
    reached = np.isin(labels, labels[ids["thermal"]])
    sparse.save_npz(out/"thermal-graph.npz", graph)
    np.savez(out/"interface.npz", fluid=ids["fluid"][nearest], thermal=ids["thermal"])
    write_json(out/"topology.json", dict(nodes=graph.shape[0], directed_edges=graph.nnz,
                                         interface_nodes=len(t), max_match_distance_m=float(distance.max()),
                                         isolated_nodes=int((np.diff(graph.indptr) == 0).sum()),
                                         graph_components=int(components),
                                         nodes_in_components_touching_fsi=int(reached.sum())))


def propagated(graph, wall, drivers):
    degree = np.maximum(np.diff(graph.indptr), 1).astype(np.float32)
    current = np.zeros((graph.shape[0], drivers.shape[1]), dtype=np.float32)
    current[wall] = drivers
    features = [current.copy()]
    for step in range(1, SCALES[-1]+1):
        current = (graph @ current) / degree[:, None]
        current[wall] = drivers
        if step in SCALES:
            features.append(current.copy())
    return np.stack(features, axis=-1)


def learn(features, target, train):
    x = features[:, train, :].reshape(-1, len(SCALES)).astype(float)
    y = target[:, train].reshape(-1).astype(float)
    gram = x.T @ x
    penalty = max(float(np.trace(gram))/len(SCALES), 1.)*1e-4
    return np.linalg.solve(gram + penalty*np.eye(len(SCALES)), x.T @ y)


def select(base, correction, truth, mask):
    before = np.linalg.norm((base[:, 5]-truth[:, 5])[mask])
    candidates = []
    for weight in (0., .25, .5, 1.):
        pred = base + weight*correction
        absolute = np.linalg.norm((pred[:, 5]-truth[:, 5])[mask])
        response = np.linalg.norm(((pred[:, 5]-pred[:, 1])-(truth[:, 5]-truth[:, 1]))[mask])
        if absolute <= before:
            candidates.append((response, weight))
    return min(candidates)[1]


def fit(data, out):
    graph = sparse.load_npz(out/"thermal-graph.npz")
    with np.load(out/"interface.npz") as pair:
        fluid, wall = pair["fluid"], pair["thermal"]
    meta = json.loads((data/"cases.json").read_text())
    pressure_range(meta["conditions"], CASES[:NTRAIN])
    p = np.array([meta["conditions"][c][2] for c in CASES])
    temperature = meta["schema"]["fields"]["fluid"].index("Temperature")

    def stack(path, column):
        return np.column_stack([np.load(path(case), mmap_mode="r")[:, column] for case in CASES])

    truth = stack(lambda c: data/f"{c}-thermal.npy", 0)
    base = stack(lambda c: out/f"{c}-thermal-pred.npy", 0)
    predicted_f = np.column_stack([np.load(out/f"{c}-fluid-pred.npy", mmap_mode="r")[fluid, 0]
                                   for c in CASES])
    true_f = np.column_stack([np.load(data/f"{c}-fluid.npy", mmap_mode="r")[fluid, temperature]
                              for c in CASES])
    if not all(np.isfinite(a).all() for a in (truth, base, predicted_f, true_f)):
        raise ValueError("Nonfinite temperatures in coupling inputs")
    interior = np.ones(len(base), dtype=bool)
    interior[wall] = False
    linear = np.empty_like(base)
    for i, pressure in enumerate(p):
        ids, weights = interpolate(p, range(NTRAIN), pressure)
        linear[:, i] = truth[:, ids] @ weights
    methods = dict(independent=base, linear=linear)
    settings = {}
    for name, inputs in (("coupled", predicted_f), ("oracle_wall", true_f)):
        x = propagated(graph, wall, inputs-base[wall])
        weights = learn(x, truth-base, slice(0, NTRAIN))
        correction = x @ weights.astype(np.float32)
        weight = select(base, correction, truth, interior)
        methods[name] = base + weight*correction
        settings[name] = dict(ridge_coefficients=weights.tolist(), validation_weight=weight)
        if name == "coupled":
            # Change only the fluid driver. Keep target case, thermal baseline and fitted weights fixed.
            swap = [4, 3, 0, 1, 2, 4, 0]
            mismatch = propagated(graph, wall, predicted_f[:, swap]-base[wall])
            swapped = mismatch @ weights.astype(np.float32)
            methods["mismatched_wall"] = base + weight*swapped
            methods["coupled_unscaled"] = base + correction
            methods["mismatched_unscaled"] = base + swapped
            del mismatch
            settings["mismatched_wall"] = dict(source_case={c: CASES[j] for c, j in zip(CASES, swap)})
        del x

    scores = {}
    for case in ("case006", "case007"):
        i = CASES.index(case)
        scores[case] = {}
        for region, ids in (("all", slice(None)), ("interior", interior), ("interface", wall)):
            scores[case][region] = {}
            for name, pred in methods.items():
                scores[case][region][name] = dict(
                    field=field_metrics(truth[ids, i:i+1], pred[ids, i:i+1], ["Temperature"]),
                    response_vs_case002=field_metrics((truth[ids, i]-truth[ids, 1])[:, None],
                                                     (pred[ids, i]-pred[ids, 1])[:, None],
                                                     ["Temperature"], True))
    write_json(out/"flow_heat.json", dict(train_cases=CASES[:NTRAIN], validation="case006",
                                         test="case007", response_anchor=ANCHOR,
                                         graph_steps=SCALES, settings=settings, scores=scores))
    archive = out.with_name(out.name+".tar.gz")
    tmp = archive.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as bundle:
        for name in ("topology.json", "fluid-export.json", "thermal-export.json", "flow_heat.json"):
            bundle.add(out/name, arcname=name)
    tmp.replace(archive)
    print(f"Return archive: {archive}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("topology", "fit"))
    parser.add_argument("out", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("--raw", type=Path)
    args = parser.parse_args()
    if args.phase == "topology":
        topology(args.raw, args.input, args.out)
    else:
        fit(args.input, args.out)


if __name__ == "__main__":
    main()
