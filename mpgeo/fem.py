"""Small-strain, isotropic thermoelastic reference FEM with linear tetrahedra."""
from pathlib import Path
import warnings

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve


def solve(xyz, tetra, temperature, force, fixed, *, young, poisson, alpha, reference_temperature):
    """Return nodal displacement and constant element stress and engineering strain."""
    n = len(xyz)
    element_count = len(tetra)
    if (xyz.shape != (n, 3) or tetra.shape != (element_count, 4) or element_count == 0
            or fixed.shape != (n, 3) or temperature.shape != (n,) or force.shape != (n, 3)
            or tetra.dtype.kind not in "iu" or np.any(tetra < 0) or np.any(tetra >= n)
            or fixed.dtype.kind != "b"
            or not all(np.isfinite(array).all() for array in (xyz, temperature, force))
            or not np.isfinite([young, poisson, alpha, reference_temperature]).all()
            or young <= 0 or not -1 < poisson < 0.5):
        raise ValueError("Invalid FEM mesh, boundary data or material parameters")
    coordinates = xyz[tetra].astype(np.float64)
    jacobian = coordinates[:, 1:] - coordinates[:, :1]
    volume = np.abs(np.linalg.det(jacobian)) / 6
    if np.any(volume <= 0):
        raise ValueError("Degenerate tetrahedron")
    gradient = np.linalg.inv(jacobian).transpose(0, 2, 1)
    gradient = np.concatenate((-gradient.sum(axis=1, keepdims=True), gradient), axis=1)
    b = np.zeros((element_count, 6, 4, 3))
    for direction in range(3):
        b[:, direction, :, direction] = gradient[:, :, direction]
    for row, (i, j) in enumerate(((0, 1), (1, 2), (2, 0)), start=3):
        b[:, row, :, i] = gradient[:, :, j]
        b[:, row, :, j] = gradient[:, :, i]
    b = b.reshape(-1, 6, 12)
    shear = young / (2 * (1 + poisson))
    lame = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    elasticity = np.diag([2 * shear] * 3 + [shear] * 3)
    elasticity[:3, :3] += lame
    thermal_strain = (
        alpha * (temperature[tetra].mean(axis=1) - reference_temperature)
    )[:, None] * np.array([1, 1, 1, 0, 0, 0])
    bt = b.transpose(0, 2, 1)
    stiffness = volume[:, None, None] * (bt @ elasticity @ b)
    element_force = volume[:, None] * np.einsum("nij,nj->ni", bt @ elasticity, thermal_strain)
    dofs = (tetra[:, :, None] * 3 + np.arange(3)).reshape(-1, 12)
    rhs = force.astype(np.float64).ravel().copy()
    np.add.at(rhs, dofs.ravel(), element_force.ravel())
    matrix = coo_matrix((stiffness.ravel(), (
        np.repeat(dofs, 12, axis=1).ravel(), np.tile(dofs, (1, 12)).ravel()
    )), shape=(3 * n, 3 * n)).tocsr()
    free = np.flatnonzero(~fixed.ravel())
    displacement = np.zeros(3 * n)
    if free.size:
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            displacement[free] = spsolve(matrix[free][:, free], rhs[free])
    if not np.isfinite(displacement).all():
        raise ValueError("FEM solution contains nonfinite values")
    strain = np.einsum("nij,nj->ni", b, displacement[dofs])
    stress = (strain - thermal_strain) @ elasticity.T
    reaction = (matrix @ displacement - rhs).reshape(n, 3)
    return dict(displacement=displacement.reshape(n, 3), stress=stress, strain=strain, reaction=reaction)


def run(options):
    with np.load(options["prediction"]) as prediction, np.load(options["mesh"]) as mesh:
        xyz = mesh["xyz"]
        if (not np.array_equal(mesh["node_id"], prediction["structural_id"])
                or not np.allclose(xyz, prediction["structural_xyz"], rtol=0, atol=1e-9)):
            raise ValueError("FEM mesh and predicted loads must have the same node ordering")
        if not prediction["temperature_valid"].all():
            raise ValueError("FEM requires mapped temperatures at every node")
        if "structural_force_N" in prediction:
            force = prediction["structural_force_N"]
        elif "force" in mesh:
            force = mesh["force"]
        else:
            raise ValueError("Provide assembled structural nodal forces, including explicit zeros if appropriate")
        results = solve(xyz, mesh["tetra"], prediction["structural_temperature_K"].ravel(),
                        force, mesh["fixed"], **options["material"])
        output = Path(options["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(output, xyz=xyz, tetra=mesh["tetra"], node_id=mesh["node_id"], **results)
