"""CPU audit of the native Data_TH interface and its backpressure response."""
import argparse
import csv
import tarfile
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from ..__main__ import write_json
from ..data_th import discover, positions, sample, structure
from ..isla.surface import exterior, triangles


ZONES = {"fluid": "HPT_S1", "thermal": "HPT_S1_Solid"}
FIELDS = {"fluid": ("Pressure", "Temperature", "Speed"), "thermal": ("Temperature",),
          "structural": ("S_eqv", "EPEL_eqv")}


def boundary(xyz, faces):
    a, b, c = xyz[faces].transpose(1, 0, 2)
    cross = np.cross(b-a, c-a)
    size = len(xyz)
    indices = faces.ravel()
    area = np.bincount(indices, np.repeat(np.linalg.norm(cross, axis=1)/6, 3), minlength=size)
    ids = np.flatnonzero(area)
    normal = np.column_stack([np.bincount(indices, np.repeat(v, 3), minlength=size)[ids]
                              for v in cross.T])
    magnitude = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = np.divide(normal, magnitude, out=np.zeros_like(normal), where=magnitude > 0)
    return ids, area[ids], normal


def match(left_xyz, right_xyz, left, right, tolerance, normal_threshold):
    a, area, n = left
    b, b_area, m = right
    distance, nearest = cKDTree(right_xyz[b]).query(left_xyz[a], workers=4)
    _, reverse = cKDTree(left_xyz[a]).query(right_xyz[b], workers=4)
    cosine = np.einsum("ij,ij->i", n, m[nearest])
    unique = reverse[nearest] == np.arange(len(a))
    close = distance <= tolerance
    accepted = close & unique & (abs(cosine) >= normal_threshold)
    chosen = nearest[accepted]
    stats = dict(source_vertices=len(a), target_vertices=len(b),
                 within_tolerance=int(close.sum()), mutual_within_tolerance=int((close & unique).sum()),
                 accepted=int(accepted.sum()),
                 source_area_fraction=float(area[accepted].sum()/area.sum()),
                 target_area_fraction=float(b_area[chosen].sum()/b_area.sum()),
                 distance_p50_p95_max=np.quantile(distance, [.5, .95, 1]).tolist(),
                 mutual_close_normal_cosine_p05_p50_p95=(
                     np.quantile(cosine[close & unique], [.05, .5, .95]).tolist()
                     if (close & unique).any() else []))
    return a[accepted], b[chosen], area[accepted], stats


def write_csv(path, rows, fields):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_section(out, section_axis, section, section_width, coordinates, labels, ids, case, quantity):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    axes = [index for index in range(3) if index != section_axis]
    fig, panels = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True, layout="constrained")
    for ax, (domain, column, field) in zip(panels.ravel(), (
        (domain, i, field) for domain, fields in FIELDS.items() for i, field in enumerate(fields)
    )):
        points = coordinates[domain][ids[domain]]
        values = labels[domain][column]
        mask = (abs(points[:, section_axis]-section) <= section_width) & np.isfinite(values)
        ax.set_title(f"{domain} {field}")
        ax.set_aspect("equal")
        if mask.any():
            lo, hi = np.quantile(values[mask], [.01, .99])
            scatter = ax.scatter(*points[mask][:, axes].T, c=values[mask], s=2, vmin=lo, vmax=hi,
                                 cmap="viridis" if quantity == "field" else "coolwarm")
            fig.colorbar(scatter, ax=ax)
        ax.set_xlabel("XYZ"[axes[0]]+" [m]")
        ax.set_ylabel("XYZ"[axes[1]]+" [m]")
    fig.suptitle(f"{case} {quantity}, {'XYZ'[section_axis]} = {section:.5g} ± {section_width:.3g} m")
    fig.savefig(out / f"{case}-{quantity}.png", dpi=160)
    plt.close(fig)


def run(args):
    if not 1 <= args.cases <= 5 or args.samples <= 0 or args.tolerance <= 0 or args.section_width <= 0:
        raise ValueError("Use 1–5 training cases and positive samples, tolerance and section width")
    cases = {f"case{i:03d}" for i in range(1, args.cases+1)}
    records = [(case, cgns, dpf, c) for geo, case, cgns, dpf, c in discover(args.raw)
               if geo == "ORI" and case in cases]
    if {r[0] for r in records} != cases or len(records) != len(cases):
        raise ValueError(f"Expected exactly one ORI record per requested case: {sorted(cases)}")
    records.sort()
    args.out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    _, cgns, dpf, _ = records[0]
    xyz, walls, inventories = {}, {}, {}
    with h5py.File(cgns) as h5:
        for domain, zone_name in ZONES.items():
            zone = h5["Base/"+zone_name]
            xyz[domain] = positions(zone)
            patches = [name for name, obj in zone["ZoneBC"].items() if isinstance(obj, h5py.Group)]
            fsi, = [name for name in patches if "FSI Interface" in name]
            walls[domain] = boundary(xyz[domain], triangles(zone[fsi], len(xyz[domain])))
            inventories[domain] = dict(patches=patches, interface=fsi, solution=list(zone["FlowSolution"]))
    with h5py.File(dpf) as h5:
        xyz["structural"] = h5["DPF/fields/field_2/data"][:].reshape(-1, 3)
        cells = h5["DPF/property_fields/property_field_2/data"][:].reshape(-1, 10)[:, :4]
        walls["structural"] = boundary(xyz["structural"], exterior(xyz["structural"], cells))

    pairings, coverage = {}, []
    for left, right in (("fluid", "thermal"), ("thermal", "structural"), ("fluid", "structural")):
        a, b, area, report = match(xyz[left], xyz[right], walls[left], walls[right],
                                   args.tolerance, .8)
        pairings[left, right] = a, b, area
        coverage.append(dict(source=left, target=right, **report))
    write_csv(args.out/"coverage.csv", coverage, list(coverage[0]))

    layers = [0., 1e-4, 2.5e-4, 5e-4, 1e-3, 2e-3, float("inf")]
    wall_tree = cKDTree(xyz["fluid"][walls["fluid"][0]])
    indices, distance, required = {}, {}, {}
    weights = {}
    for domain, coord in xyz.items():
        ids = sample(rng, len(coord), args.samples)
        dist, _ = wall_tree.query(coord[ids], workers=4)
        interior = ~np.isin(ids, walls[domain][0])
        indices[domain], distance[domain] = ids[interior], dist[interior]
        extra = [ab[side] for pair, ab in pairings.items()
                 for side, name in enumerate(pair) if name == domain]
        required[domain] = np.unique(np.concatenate([ids, walls[domain][0], *extra]))
        weights[domain] = walls[domain][1]

    def gather(domain, ids, values):
        return values[domain][:, np.searchsorted(required[domain], ids)]

    data = {}
    conditions = {}
    for case, cgns, dpf, condition in records:
        values = {}
        with h5py.File(cgns) as h5:
            for domain, zone_name in ZONES.items():
                zone = h5["Base/"+zone_name]
                np.testing.assert_array_equal(positions(zone), xyz[domain])
                sol = zone["FlowSolution"]
                ids = required[domain]
                fields = [sol[field+"/ data"][:][ids] for field in FIELDS[domain] if field != "Speed"]
                if domain == "fluid":
                    fields.append(np.sqrt(sum(sol["Velocity"+axis+"/ data"][:][ids]**2 for axis in "XYZ")))
                values[domain] = np.asarray(fields)
        coord, _, labels = structure(dpf, rng, None)
        np.testing.assert_array_equal(coord, xyz["structural"])
        values["structural"] = labels[required["structural"]].T
        data[case] = values
        conditions[case] = condition.tolist()
        print(f"Read {case}", flush=True)

    anchor = "case002" if "case002" in cases else "case001"
    summary, cross = [], []
    for case, values in data.items():
        variants = {"field": values}
        if case != anchor:
            variants["response"] = {d: v-data[anchor][d] for d, v in values.items()}
        for kind, fields in variants.items():
            for domain in FIELDS:
                groups = [("wall", walls[domain][0], weights[domain])]
                groups += [(f"{lo:g}–{hi:g}", indices[domain][(distance[domain] >= lo) &
                           (distance[domain] < hi)], None) for lo, hi in zip(layers, layers[1:])]
                for region, ids, weight in groups:
                    for field, row in zip(FIELDS[domain], gather(domain, ids, fields)):
                        valid = np.isfinite(row)
                        x = row[valid].astype(float)
                        w = weight[valid] if weight is not None else None
                        summary.append(dict(case=case, quantity=kind, domain=domain, region=region,
                                            field=field, finite=len(x), sampled=len(ids),
                                            mean=float(np.average(x, weights=w)) if len(x) else None,
                                            rms=float(np.sqrt(np.average(x*x, weights=w))) if len(x) else None,
                                            p05_p50_p95=np.quantile(x, [.05, .5, .95]).tolist() if len(x) else []))
            for (left, right), (a, b, area) in pairings.items():
                for i, x in enumerate(gather(left, a, fields)):
                    for j, y in enumerate(gather(right, b, fields)):
                        mask = np.isfinite(x) & np.isfinite(y)
                        w = area[mask]
                        xx, yy = x[mask].astype(float), y[mask].astype(float)
                        correlation = None
                        if len(w) > 1:
                            xx -= np.average(xx, weights=w)
                            yy -= np.average(yy, weights=w)
                            scale = np.sqrt(np.dot(w, xx**2)*np.dot(w, yy**2))
                            if scale > 0:
                                correlation = float(np.dot(w, xx*yy)/scale)
                        cross.append(dict(case=case, quantity=kind, source=left, target=right,
                                          source_field=FIELDS[left][i], target_field=FIELDS[right][j],
                                          finite_pairs=len(w), weighted_correlation=correlation))
    write_csv(args.out/"layers.csv", summary, list(summary[0]))
    write_csv(args.out/"cross_domain.csv", cross, list(cross[0]))

    axis = "xyz".index(args.section_axis)
    section = args.section_at
    if section is None:
        extent = xyz["fluid"][walls["fluid"][0], axis]
        section = float((extent.min()+extent.max())/2)
    plot_section(args.out, axis, section, args.section_width, xyz, data[anchor], required, anchor, "field")
    last = records[-1][0]
    if last != anchor:
        delta = {d: v-data[anchor][d] for d, v in data[last].items()}
        plot_section(args.out, axis, section, args.section_width, xyz, delta, required, last, "response")
    write_json(args.out/"audit.json", dict(conditions=conditions, anchor=anchor, inventories=inventories,
                                          wall_patch_note="One named FSI patch per CFX domain",
                                          structural_wall_note="Entire linearized structural exterior",
                                          layer_distance="Euclidean distance to nearest fluid FSI vertex in m",
                                          weights="Wall means/RMS and correlations use source vertex area; quantiles unweighted",
                                          tolerance_m=args.tolerance, min_abs_normal_cosine=.8,
                                          section=dict(axis=args.section_axis, at_m=section,
                                                       half_width_m=args.section_width)))
    archive = args.out.with_name(args.out.name+".tar.gz")
    tmp = archive.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as bundle:
        for file in sorted(args.out.iterdir()):
            bundle.add(file, arcname=file.name)
    tmp.replace(archive)
    print(f"Return archive: {archive}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--cases", type=int, default=5)
    parser.add_argument("--samples", type=int, default=300000)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--section-axis", choices="xyz", default="z")
    parser.add_argument("--section-at", type=float)
    parser.add_argument("--section-width", type=float, default=.001)
    run(parser.parse_args())
