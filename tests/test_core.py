import unittest

import numpy as np
import torch

from mpgeo.fem import solve
from mpgeo.model import CoupledModel, transfer


class CoreTests(unittest.TestCase):
    def test_sparse_transfer_gradient_and_mask(self):
        values = torch.tensor([[2.], [4.]], requires_grad=True)
        result = transfer(values, torch.tensor([[0, 1], [0, 1]]), torch.tensor([[.25, .75], [0., 0.]]))
        torch.testing.assert_close(result, torch.tensor([[3.5], [0.]]))
        result.sum().backward()
        torch.testing.assert_close(values.grad, torch.tensor([[.25], [.75]]))

    def test_interface_and_one_way_structural_map(self):
        torch.set_num_threads(1)
        domains = ("fluid", "thermal", "structural")
        model = CoupledModel(dict.fromkeys(domains, 3), dict(zip(domains, (6, 1, 2))),
                             width=8, heads=2, slices=dict.fromkeys((*domains, "interface"), 3), depth=2)
        batch = dict(
            x=dict(zip(domains, (torch.randn(5, 3), torch.randn(3, 3), torch.randn(4, 3)))),
            measure=dict.fromkeys(domains),
            pair=(torch.tensor([0, 4]), torch.tensor([2, 0])),
            area=torch.tensor([1., 2.]), interface_geometry=torch.zeros(2, 7),
            temperature_map=(torch.tensor([[0], [1], [2], [0]]), torch.ones(4, 1)),
            pressure_map=(torch.tensor([0, 4]), torch.tensor([2, 2]), torch.ones(2, 3)),
            pressure_mean=1000., pressure_scale=10., force_scale=100., flux_scale=100.,
        )
        result = model(batch)
        self.assertEqual(result["structural"].shape, (4, 2))
        torch.testing.assert_close(result["fluid_power"].sum() + result["thermal_power"].sum(), torch.zeros(()))
        self.assertEqual((result["force"][:, 0] != 0).sum().item(), 1)
        batch["x"]["structural"] += 1
        torch.testing.assert_close(result["fluid"], model(batch)["fluid"])
        result["structural"].square().mean().backward()
        self.assertGreater(model.thermal.output[-1].weight.grad.norm().item(), 0)
        self.assertGreater(model.fluid.output[-1].weight.grad.norm().item(), 0)

    def test_thermoelastic_tetra_free_expansion(self):
        xyz = np.vstack((np.zeros(3), np.eye(3)))
        fixed = np.array([[1, 1, 1], [0, 1, 1], [0, 0, 1], [0, 0, 0]], bool)
        result = solve(xyz, np.array([[0, 1, 2, 3]]), np.full(4, 400.), np.zeros((4, 3)), fixed,
                       young=2e11, poisson=0.3, alpha=1e-5, reference_temperature=300.)
        np.testing.assert_allclose(result["displacement"], 1e-3 * xyz, atol=1e-12)
        np.testing.assert_allclose(result["stress"], 0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
