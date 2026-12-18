"""Data_TH named CGNS patches and linearized SOLID187 exterior faces."""
import h5py
import numpy as np


def triangles(section, size):
    kind = int(section[" data"][0])
    conn = section["ElementConnectivity/ data"][:].astype(np.int64).ravel()
    start, end = section["ElementRange/ data"][:].ravel()
    count = int(end - start + 1)
    if kind == 20:
        offsets = section["ElementStartOffset/ data"][:].ravel()
        if len(offsets) != count + 1 or offsets[0] != 0 or offsets[-1] != len(conn):
            raise ValueError(f"Invalid offsets in {section.name}")
        widths = np.diff(offsets) - 1
        if not np.isin(widths, [3, 4]).all() or not np.array_equal(
                conn[offsets[:-1]], np.where(widths == 3, 5, 7)):
            raise ValueError(f"Expected mixed TRI_3/QUAD_4 in {section.name}")
        groups = [conn[offsets[:-1][widths == n, None] + np.arange(1, n + 1)] for n in (3, 4)]
    elif kind in (5, 7):
        groups = [conn.reshape(count, 3 if kind == 5 else 4)]
    else:
        raise ValueError(f"Unsupported boundary type {kind} in {section.name}")
    faces = np.concatenate([g[:, :3] for g in groups] +
                           [g[:, [0, 2, 3]] for g in groups if g.shape[1] == 4]) - 1
    if not len(faces) or faces.min() < 0 or faces.max() >= size:
        raise ValueError(f"Invalid face indices in {section.name}")
    return faces


def exterior(xyz, cells):
    # Opposite vertex identifies the interior half-space even for reversed tetrahedra.
    rows = cells[:, [[1, 2, 3, 0], [0, 2, 3, 1], [0, 1, 3, 2], [0, 1, 2, 3]]].reshape(-1, 4)
    _, first, counts = np.unique(np.sort(rows[:, :3], axis=1), axis=0,
                                 return_index=True, return_counts=True)
    if (counts > 2).any():
        raise ValueError("Nonmanifold structural mesh")
    outer = rows[first[counts == 1]]
    a, b, c, d = xyz[outer].transpose(1, 0, 2)
    flip = (np.cross(b - a, c - a) * (d - a)).sum(1) > 0
    outer[flip, :2] = outer[flip, 1::-1]
    return outer[:, :3]


def tokens(xyz, faces, category, limit, rng, paired=None):
    # Keep a real incident triangle for each paired vertex, even beyond the random budget.
    selected = np.arange(len(faces))
    if limit is not None and limit < len(faces):
        if limit < 1:
            raise ValueError("boundary_per_patch must be positive or null")
        selected = rng.choice(len(faces), limit, replace=False)
    if paired is not None:
        lookup = np.full(len(xyz), -1, dtype=np.int64)
        lookup[faces.ravel()] = np.repeat(np.arange(len(faces)), 3)
        incident = lookup[paired]
        if (incident < 0).any():
            raise ValueError("FSI pair outside named face section")
        selected = np.union1d(selected, incident)
    points = xyz[faces[selected]].astype(np.float64)
    a, b, c = points.transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    norm = np.linalg.norm(cross, axis=1, keepdims=True)
    if not len(norm) or (norm <= 0).any() or not np.isfinite(points).all():
        raise ValueError("Empty or degenerate ISLA boundary")
    roles = np.broadcast_to(np.eye(6)[category], (len(a), 6))
    table = np.column_stack((points.mean(1), cross / norm, norm / 2, roles))
    return table, None if paired is None else np.searchsorted(selected, incident)


def prepare_surfaces(cgns, dpf, arrays, limit, rng):
    from ..data_th import positions, patch_category

    with h5py.File(cgns) as h5:
        for domain, name, side in (("fluid", "HPT_S1", "f"), ("thermal", "HPT_S1_Solid", "t")):
            zone = h5["Base/" + name]
            xyz = positions(zone)
            paired = arrays[domain + "_id"][arrays["interface_" + side]] - 1
            patches = []
            for label, group in zone["ZoneBC"].items():
                if not isinstance(group, h5py.Group):
                    continue
                category = patch_category(label)
                patch, ids = tokens(xyz, triangles(zone[label], len(xyz)), category,
                                    limit, rng, paired if category == 0 else None)
                if ids is not None:
                    arrays["boundary_" + side] = ids + sum(map(len, patches))
                patches.append(patch)
            arrays[domain + "_boundary"] = np.concatenate(patches)
    with h5py.File(dpf) as h5:
        xyz = h5["DPF/fields/field_2/data"][:].reshape(-1, 3)
        cells = h5["DPF/property_fields/property_field_2/data"][:].reshape(-1, 10)[:, :4]
        arrays["structural_boundary"], _ = tokens(xyz, exterior(xyz, cells), 5, limit, rng)
