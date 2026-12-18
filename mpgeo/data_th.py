"""Read the CFX and DPF layouts observed in Data_TH."""
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import ZipFile

import h5py
import numpy as np
from scipy.spatial import cKDTree

FLUID = ("VelocityX", "VelocityY", "VelocityZ", "Pressure", "Temperature", "SpeciesDensity")
STRUCTURE = ("S_eqv", "EPEL_eqv")
DOMAINS = ("fluid", "thermal", "structural")
CONDITIONS = ("inlet_total_pressure", "inlet_total_temperature", "outlet_pressure",
              "coolant_temperature", "leading_ratio", "pressure_side_ratio",
              "trailing_ratio", "shroud_ratio", "hub_ratio")


def read_conditions(root):
    with ZipFile(root / "工况参数.xlsx") as excel:
        sheet = ElementTree.fromstring(excel.read("xl/worksheets/sheet1.xml"))
        strings = ElementTree.fromstring(excel.read("xl/sharedStrings.xml"))
    shared = ["".join(node.itertext()).strip() for node in strings]
    conditions = {}
    for row in sheet.findall(".//{*}row"):
        cells = {cell.attrib["r"].rstrip("0123456789"): cell for cell in row}
        key = cells.get("A")
        value = None if key is None else key.findtext("{*}v")
        if value is None:
            continue
        name = shared[int(value)] if key.get("t") == "s" else value
        match = re.fullmatch(r"(?:case|工况)\s*0*(\d+)", name, re.IGNORECASE)
        if match:
            conditions[f"case{int(match[1]):03}"] = np.array(
                [float(cells[column].findtext("{*}v")) for column in "BCDEFGHIJ"], np.float32
            )
    if not conditions:
        raise ValueError("No conditions found in Data_TH workbook")
    return conditions


def discover(root):
    conditions = read_conditions(root)
    for directory in sorted(root.glob("*/case*_*")):
        case = directory.name.split("_")[0]
        cgns, dpf = (list(directory.glob(pattern)) for pattern in ("*_FSI.cgns", "*_stress.h5"))
        if case not in conditions or len(cgns) != 1 or len(dpf) != 1:
            raise ValueError(f"Incomplete or ambiguous case: {directory}")
        yield directory.parent.name, case, cgns[0], dpf[0], conditions[case]


def positions(zone):
    return np.column_stack([zone[f"GridCoordinates/Coordinate{axis}/ data"][:] for axis in "XYZ"])


def patch_vertices(zone, name, size, use_faces):
    if use_faces:
        from .isla.surface import triangles
        return np.unique(triangles(zone[name], size))
    return zone[f"ZoneBC/{name}/PointList/ data"][:].ravel() - 1


def interface(fluid, thermal, xyz_f, xyz_t, rng, count, use_faces=False):
    sides = []
    for zone, xyz in ((fluid, xyz_f), (thermal, xyz_t)):
        names = [name for name in zone["ZoneBC"] if "FSI Interface" in name]
        if len(names) != 1:
            raise ValueError(f"Expected one FSI interface in {zone.name}")
        name = names[0]
        sides.append(patch_vertices(zone, name, len(xyz), use_faces))
    f, t = sides
    if f.shape == t.shape:
        valid = (f >= 0) & (t >= 0)
        pairs = np.unique(np.stack([f[valid], t[valid]], axis=1), axis=0)
        if len(pairs) and np.max(np.linalg.norm(
            xyz_f[pairs[:, 0]] - xyz_t[pairs[:, 1]], axis=1
        )) <= 1e-6:
            return pairs[sample(rng, len(pairs), count)], 1.0
    # For unaligned PointLists, retain only colocated vertices on the two named patches.
    f = np.unique(f[f >= 0])
    t = np.unique(t[t >= 0])
    if not len(f) or not len(t):
        raise ValueError("Missing FSI patch vertices")
    candidates = f[sample(rng, len(f), None if count is None else 4 * count)]
    distance, neighbor = cKDTree(xyz_t[t]).query(xyz_f[candidates], workers=4)
    colocated = distance <= 1e-6
    pairs = np.column_stack((candidates[colocated], t[neighbor[colocated]]))
    if not len(pairs):
        raise ValueError("No colocated FSI vertices; supply a common interface projection")
    return pairs[sample(rng, len(pairs), count)], float(colocated.mean())


def sample(rng, size, limit):
    if limit is None or size <= limit:
        return np.arange(size)
    return np.sort(rng.choice(size, size=limit, replace=False))


def patch_category(name):
    key = name.lower()
    return next((col for term, col in (
            ("fsi interface", 0), ("cooling", 1), ("inlet", 2), ("outlet", 3),
            (" per ", 4)
        ) if term in key), 5)


def sampled_domain(zone, xyz, ids, fields, use_faces=False):
    solution = zone["FlowSolution"]
    if "GridLocation" in solution:
        location = bytes(solution["GridLocation/ data"][:]).strip(b"\x00 ")
        if location != b"Vertex":
            raise ValueError(f"Unsupported CGNS solution location: {location!r}")
    # CFX arrays are contiguous; NumPy gathers are faster than HDF5 point selections.
    variables = [solution[f"{field}/ data"] for field in fields]
    if any(var.shape != (len(xyz),) for var in variables):
        raise ValueError(f"Expected vertex fields for {zone.name}")
    patch = np.zeros((len(ids), 6), np.float32)
    for name, group in zone["ZoneBC"].items():
        if not isinstance(group, h5py.Group) or (not use_faces and "PointList" not in group):
            continue
        indices = patch_vertices(zone, name, len(xyz), use_faces)
        category = patch_category(name)
        patch[:, category] = np.maximum(patch[:, category], np.isin(ids, indices))
    return xyz[ids], patch, np.column_stack([var[:][ids] for var in variables])


def structure(path, rng, limit):
    with h5py.File(path) as h5:
        dpf = h5["DPF"]
        coords = dpf["fields/field_2"]
        conn = dpf["property_fields/property_field_2"]
        xyz = coords["data"][:].reshape(-1, 3)
        corners = conn["data"][:].reshape(-1, 10)[:, :4].ravel()
        scoping = dpf[f"scopings/{coords.attrs['scoping_reference']}/ids"][:]
        if len(scoping) != len(xyz) or len(np.unique(scoping)) != len(xyz):
            raise ValueError("Invalid DPF nodal scoping")
        # DPF connectivity stores zero-based indices into the mesh coordinate field.
        if corners.min() < 0 or corners.max() >= len(xyz):
            raise ValueError("DPF connectivity outside mesh")
        ids = sample(rng, len(xyz), limit)
        counts = np.bincount(corners, minlength=len(xyz))[ids]
        labels = []
        names = set(dpf["results/available_results"][:].astype(str))
        if names != set(STRUCTURE):
            raise ValueError(f"Unexpected Data_TH result manifest: {names}")
        for field_name in ("field_4", "field_3"):
            field = dpf[f"fields/{field_name}"]
            if field.attrs["scoping_reference"] != conn.attrs["scoping_reference"]:
                raise ValueError("DPF result and connectivity element order differ")
            values = field["data"][:]
            if values.shape != corners.shape:
                raise ValueError("Expected four corner values per SOLID187 element")
            totals = np.bincount(corners, weights=values, minlength=len(xyz))[ids]
            labels.append(np.divide(totals, counts, out=np.full(len(ids), np.nan), where=counts > 0))
    return xyz[ids], scoping[ids], np.column_stack(labels)


def volume_map(source, target, neighbors, max_distance):
    distance, indices = cKDTree(source).query(target, k=list(range(1, min(neighbors, len(source)) + 1)))
    exact = distance == 0
    weights = np.where(distance <= max_distance, 1 / np.maximum(distance, 1e-12), 0)
    weights = np.where(exact.any(axis=1, keepdims=True), exact, weights)
    total = weights.sum(axis=1, keepdims=True)
    return indices, np.divide(weights, total, out=np.zeros_like(weights), where=total > 0), distance[:, 0]


def convert(cgns, dpf, condition, limits, rng, max_distance, neighbors, use_faces=False):
    with h5py.File(cgns) as h5:
        f, t = (h5[f"Base/{name}"] for name in ("HPT_S1", "HPT_S1_Solid"))
        xyz_f, xyz_t = positions(f), positions(t)
        pairs, interface_coverage = interface(f, t, xyz_f, xyz_t, rng, limits.get("interface"), use_faces)
        ids_f, ids_t = (
            np.union1d(sample(rng, len(xyz), limits.get(domain)), paired)
            for xyz, domain, paired in zip((xyz_f, xyz_t), DOMAINS, pairs.T)
        )
        xf, pf, yf = sampled_domain(f, xyz_f, ids_f, FLUID, use_faces)
        xt, pt, yt = sampled_domain(t, xyz_t, ids_t, ("Temperature",), use_faces)
    xm, ids_m, ym = structure(dpf, rng, limits.get("structural"))
    i, w, d = volume_map(xt, xm, neighbors, max_distance)
    return dict(
        conditions=condition, fluid_xyz=xf, thermal_xyz=xt, structural_xyz=xm,
        fluid_id=ids_f+1, thermal_id=ids_t+1, structural_id=ids_m,
        fluid_features=pf, thermal_features=pt, structural_features=np.empty((len(xm), 0)),
        fluid_y=yf, thermal_y=yt, structural_y=ym,
        interface_candidate_coverage=interface_coverage,
        interface_f=np.searchsorted(ids_f, pairs[:, 0]),
        interface_t=np.searchsorted(ids_t, pairs[:, 1]),
        temperature_indices=i, temperature_weights=w, temperature_distance=d,
    )
