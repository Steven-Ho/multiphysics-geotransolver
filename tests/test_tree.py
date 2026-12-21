import unittest

import torch

from mpgeo.isla.model import Domain
from mpgeo.isla.tree import Tree


class TreeReadTests(unittest.TestCase):
    def test_dense_equivalence_and_far_pooling(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        surface = torch.rand(96, 13)
        surface[:, 6] += .1
        surface[:, 7:] = 0
        surface[:64, 7] = 1
        surface[64:, 8] = 1
        x = torch.rand(13, 3)
        x[-1] += 10
        nearest = torch.cdist(x, surface[:, :3]).argmin(1)
        net = Domain(3, 2, 16, 4, 1, 240)
        # Exercise the actual kernel path instead of the initial zero-output projection.
        torch.nn.init.normal_(net.reads[0].out.weight, std=.1)

        def evaluate(tree):
            net.zero_grad(set_to_none=True)
            h = net.start(surface, torch.ones(16))
            _, state = net.encode(0, h, surface)
            y = net.decode(x, surface, [state], nearest, tree)
            y.square().mean().backward()
            return y.detach(), torch.cat([p.grad.flatten() for p in net.parameters()])

        exact = evaluate(None)
        opened = Tree(surface, x, 1e-8, 240)
        self.assertEqual(opened.mean, len(surface))
        for a, b in zip(exact, evaluate(opened)):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-4)
        cached = Tree(surface, x, 1., 240)
        self.assertLess(cached.mean, len(surface))
        self.assertGreater(cached.maximum, cached.mean)
        for _, ids in cached.blocks:
            mass = (cached.geometry[ids.long(), 6] * (ids >= 0)).sum(1)
            torch.testing.assert_close(mass, surface[:, 6].sum().expand_as(mass))
        for a, b in zip(evaluate(cached), evaluate(Tree(surface, x, 1., 96))):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-4)
