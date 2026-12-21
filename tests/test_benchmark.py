import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from test_isla import fixture
from mpgeo.benchmark.data import create, read
from mpgeo.benchmark.model import Benchmark, MODES, match
from mpgeo.benchmark.train import train, score


def tiny(root):
    cgns, dpf = fixture(root)
    cases = [("ORI", f"case00{i}", cgns, dpf, np.ones(9) * p)
             for i, p in enumerate([1, 3, 5, 7, 9, 4, 6], 1)]
    with patch("mpgeo.__main__.discover", return_value=cases):
        create(root, root, "small")


class BenchmarkTests(unittest.TestCase):
    def test_matrix(self):
        torch.set_num_threads(1)
        device = torch.device(os.getenv("MP_TEST_DEVICE", "cpu"))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tiny(root)
            manifest = json.loads((root / "manifest.json").read_text())
            b = read(root, manifest, device, True)["train"][0]
            for family in "GI":
                for mode in MODES:
                    name = family + mode
                    width, count = match(name)
                    torch.manual_seed(42)
                    model = Benchmark(name, width, 12).to(device)
                    self.assertEqual(count, sum(p.numel() for p in model.parameters()))
                    args = (model, b, manifest["stats"], manifest["config"]["schema"])
                    loss = score(*args, True)
                    loss.backward()
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                        for p in model.parameters()), name)
                    with torch.no_grad():
                        val = score(*args, False)
                        if mode in ("loss", "3"):
                            self.assertGreater(loss.item(), val.item())
                        else:
                            torch.testing.assert_close(loss, val)
                        if family == "I":
                            expected = model(b)
                            for net in model.nets.values():
                                net.pair_budget = 1024
                            for d, y in model(b).items():
                                torch.testing.assert_close(y, expected[d], atol=2e-5, rtol=1e-4)
            for name in ("G3", "I3"):
                train(root, "smoke", name, 1, device, 1024, True)
                self.assertTrue((root / "smoke" / name / "ORI_case007.npz").exists())
