"""CPU-only parity check using a noncontiguous sample and an uneven domain split."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from test_benchmark import tiny
from mpgeo import parallel
from mpgeo.benchmark.data import digest
from mpgeo.benchmark.native import MODELS, evaluate
from mpgeo.benchmark.model import Benchmark
from mpgeo.case import load, unscale


def run(root, rank, size, port):
    torch.set_num_threads(1)
    with patch.dict(os.environ, WORLD_SIZE=str(size), RANK=str(rank),
                    MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port)):
        with parallel.runtime("cpu"):
            cases = [("ORI", f"case00{i}", root / "tiny.cgns", None, None) for i in (6, 7)]
            with patch("mpgeo.benchmark.native.discover", return_value=cases):
                evaluate(root, root, root / str(size), torch.device("cpu"), count=10)


class TestNative(unittest.TestCase):
    def test_native(self):
        import socket
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            tiny(root)
            manifest = json.loads((root / "manifest.json").read_text())
            for i in (6, 7):
                path = root / "prepared" / f"ORI_case00{i}.npz"
                with np.load(path) as data:
                    a = dict(data)
                rows = np.array([9, 3, 2, 1, 0, 6])
                a["interface_f"] = np.array([list(rows).index(j) for j in a["interface_f"]])
                for key in ("fluid_xyz", "fluid_id", "fluid_features", "fluid_y"):
                    a[key] = a[key][rows]
                np.savez(path, **a)
                manifest["checks"][path.name] = digest(path)
            (root / "manifest.json").write_text(json.dumps(manifest))
            for name in MODELS:
                model = Benchmark(name, 16).eval()
                folder = root / "geo400" / name
                folder.mkdir(parents=True)
                torch.save(dict(name=name, width=16, state=model.state_dict(), epoch=5), folder / "best.pt")
                (folder / "settings.json").write_text(json.dumps(dict(checks=manifest["checks"], epochs=400)))
                (folder / "summary.json").write_text(json.dumps(dict(best_epoch=5)))
                for i in (6, 7):
                    filename = f"ORI_case00{i}.npz"
                    batch = load(root / "prepared" / filename, manifest["config"]["schema"],
                                 manifest["stats"], "cpu")
                    pred = unscale(model(batch), manifest["stats"], "fluid")
                    np.savez(folder / filename, fluid=pred.detach().numpy())
            run(root, 0, 1, 0)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            torch.multiprocessing.spawn(worker, args=(root, port), nprocs=3)
            for name in MODELS:
                for i in (6, 7):
                    filename = f"{name}_case00{i}.npz"
                    with np.load(root / "1" / filename) as a, np.load(root / "3" / filename) as b:
                        np.testing.assert_array_equal(b["fluid_id"], np.arange(1, 11))
                        np.testing.assert_allclose(a["fluid_prediction"], b["fluid_prediction"], rtol=1e-5)


def worker(rank, root, port):
    run(root, rank, 3, port)
