import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch
import yaml

from mpgeo.__main__ import build_model, prepare, train, predict
from mpgeo.case import fit_stats, load
from mpgeo.data_th import DOMAINS, FLUID
from mpgeo.isla.surface import exterior, triangles


def fixture(root):
    xyz = np.vstack((np.zeros(3), np.eye(3), np.full((6, 3), .2))) * .01 + [.45, 0, .36]
    faces = exterior(xyz, np.arange(4)[None])
    cgns, dpf = root / "tiny.cgns", root / "tiny.h5"
    with h5py.File(cgns, "w") as h:
        for zone in ("HPT_S1", "HPT_S1_Solid"):
            z = h.create_group("Base/" + zone)
            for axis, values in zip("XYZ", xyz.T):
                z[f"GridCoordinates/Coordinate{axis}/ data"] = values
            for k, field in enumerate(FLUID):
                z[f"FlowSolution/{field}/ data"] = np.arange(len(xyz)) + k + 300.
            z["ZoneBC/FSI Interface/PointList/ data"] = np.arange(101, 105)
            z["FSI Interface/ data"] = [5]
            z["FSI Interface/ElementRange/ data"] = [1, 4]
            z["FSI Interface/ElementConnectivity/ data"] = faces.ravel() + 1
    with h5py.File(dpf, "w") as h:
        g = h.create_group("DPF")
        g["fields/field_2/data"] = xyz.ravel()
        g["fields/field_2"].attrs["scoping_reference"] = "nodes"
        g["scopings/nodes/ids"] = np.arange(1, 11)
        g["property_fields/property_field_2/data"] = np.arange(10)
        g["results/available_results"] = [b"S_eqv", b"EPEL_eqv"]
        for name in ("property_fields/property_field_2", "fields/field_3", "fields/field_4"):
            group = g.require_group(name)
            group.attrs["scoping_reference"] = "elements"
            if "data" not in group:
                group["data"] = np.arange(4.) + 1
    return cgns, dpf


class ISLATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name)
        cls.root = root
        cls.device = os.getenv("MP_TEST_DEVICE", "cpu")
        cfg = yaml.safe_load((Path(__file__).parents[1] / "configs/data_th_isla_smoke.yaml").read_text())
        cfg["data"].update(prepared=str(root), boundary_per_patch=1)
        cfg["training"].update(output=str(root), device=cls.device)
        cfg["inference"].update(output=str(root / "out"), checkpoint=str(root / "best.pt"), device=cls.device)
        cgns, dpf = fixture(root)
        cases = [("ORI", f"case00{i}", cgns, dpf, np.ones(9) * i) for i in (1, 4, 6, 7)]
        with patch("mpgeo.__main__.discover", return_value=cases):
            prepare(cfg)
        cls.cfg = cfg
        path = root / "ORI_case001.npz"
        stats = fit_stats([path], cfg["schema"]["fields"])
        cls.batch = load(path, cfg["schema"], stats, cls.device)

    def test_pipeline(self):
        train(self.cfg)
        predict(self.cfg)
        with np.load(self.root / "out/ORI_case007.npz") as data:
            for d, size in zip(DOMAINS, (6, 1, 2)):
                values = data[d + "_prediction"]
                self.assertEqual(values.shape, (10, size))
                self.assertTrue(np.isfinite(values).all())

    def test_modes(self):
        batch = dict(self.batch)
        for mode in ("independent", "sequential", "cht", "full"):
            params = dict(self.cfg["model"], coupling=mode, query_chunk_pairs=12)
            model = build_model(inputs={d: x.shape[1] for d, x in batch["x"].items()},
                                outputs=dict(zip(DOMAINS, (6, 1, 2))), **params).to(self.device)
            if mode == "full":
                with self.assertRaisesRegex(ValueError, "pressure operator"):
                    model(batch)
                batch["pressure_map"] = (*batch["pair"], torch.ones(4, 3, device=self.device))
            out = model(batch)
            out["structural"].square().mean().backward()
            for d, expected in (("fluid", mode in ("cht", "full")), ("thermal", mode != "independent")):
                grad = model.domains[d].seed[0].weight.grad
                self.assertEqual(grad is not None and grad.norm().item() > 0, expected)
            if mode == "full":
                self.assertGreater(model.domains["fluid"].head[-1].weight.grad[3].norm().item(), 0)
            for domain in model.domains.values():
                domain.pair_budget = 1000
            with torch.no_grad():
                whole = model(batch)
                for d in DOMAINS:
                    torch.testing.assert_close(out[d], whole[d], atol=2e-5, rtol=1e-4)

    @unittest.skipUnless(os.getenv("MP_TEST_DEVICE", "").startswith("cuda"), "GPU probe")
    def test_gpu_update(self):
        n, faces = 512, 320
        device = self.device
        torch.cuda.reset_peak_memory_stats(device)
        x = {d: torch.randn(n, a.shape[1], device=device) for d, a in self.batch["x"].items()}
        boundary = {}
        for d in DOMAINS:
            table = torch.randn(faces, 13, device=device)
            table[:, 3:6] = torch.nn.functional.normalize(table[:, 3:6])
            table[:, 6] = 0.01
            table[:, 7:] = self.batch["boundary"][d][0, 7:]
            boundary[d] = table
        boundary["f"] = boundary["t"] = torch.arange(64, device=device)
        local = dict(self.batch, x=x, boundary=boundary,
                     interface_geometry=torch.randn(64, 7, device=device),
                     temperature_map=(torch.arange(n, device=device)[:, None],
                                      torch.ones(n, 1, device=device)))
        model = build_model(inputs={d: a.shape[1] for d, a in x.items()},
                            outputs=dict(zip(DOMAINS, (6, 1, 2))), **self.cfg["model"]).to(device)
        optimizer = torch.optim.AdamW(model.parameters())
        out = model(local)
        loss = sum(out[d].square().mean() for d in DOMAINS)
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        optimizer.step()
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
        print("GPU probe", torch.cuda.get_device_name(device), "peak bytes",
              torch.cuda.max_memory_allocated(device), "loss", loss.item())

    def test_faces(self):
        xyz = np.vstack((np.zeros(3), np.eye(3), [0, 0, -1]))
        faces = exterior(xyz, np.array([[0, 1, 2, 3], [0, 1, 2, 4]]))
        self.assertEqual(len(faces), 6)
        a, b, c = xyz[faces].transpose(1, 0, 2)
        self.assertTrue(((np.cross(b-a, c-a) * (xyz.mean(0)-a)).sum(1) < 0).all())
        with h5py.File(self.root / "mixed.h5", "w") as h:
            h[" data"] = [20]
            h["ElementRange/ data"] = [2, 3]
            h["ElementStartOffset/ data"] = [0, 4, 9]
            h["ElementConnectivity/ data"] = [5, 1, 2, 3, 7, 1, 2, 3, 4]
            self.assertEqual(triangles(h, 4).shape, (3, 3))
