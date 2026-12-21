"""One immutable prepared split per experiment size."""
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
import yaml

from ..__main__ import datasets, prepare, write_json
from ..case import fit_stats, load
from ..data_th import DOMAINS


def digest(path):
    with path.open("rb") as stream:
        value = sha256()
        for part in iter(lambda: stream.read(1048576), b""):
            value.update(part)
    return value.hexdigest()


def create(root, raw, size):
    config = yaml.safe_load((Path(__file__).parents[2] / "configs/data_th_isla_ori.yaml").read_text())
    data = config["data"]
    data.update(root=str(raw), prepared=str(root.resolve() / "prepared"), boundary_per_patch=256)
    if size == "full":
        data.update(limits=dict.fromkeys((*DOMAINS, "interface")), boundary_per_patch=None)
    elif size == "small":
        data.update(limits=dict.fromkeys(DOMAINS, 512) | {"interface": 64}, boundary_per_patch=64)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "manifest.json").exists():
        raise FileExistsError("Use a new run directory or reuse the existing manifest")
    prepare(config)
    files = datasets(config)
    stats = fit_stats(files["train"], config["schema"]["fields"])
    checks = {path.name: digest(path) for paths in files.values() for path in paths}
    write_json(root / "manifest.json", dict(size=size, config=config, stats=stats, checks=checks,
                                          splits={k: [p.name for p in v] for k, v in files.items()}))


def read(root, manifest, device, isla):
    schema, stats = manifest["config"]["schema"], manifest["stats"]
    result = {}
    for phase, names in manifest["splits"].items():
        result[phase] = []
        for name in names:
            path = root / "prepared" / name
            if digest(path) != manifest["checks"][name]:
                raise ValueError(f"Modified case {name}")
            b = load(path, schema, stats, device)
            b["name"] = path.stem
            b["nearest"] = {}
            if isla:
                for d in DOMAINS:
                    centres = b["boundary"][d][:, :3].cpu().numpy()
                    indices = cKDTree(centres).query(b["x"][d][:, :3].cpu().numpy())[1]
                    b["nearest"][d] = torch.as_tensor(indices, device=device)
            b["truth_temperature"] = ((b["labels"]["thermal"] - stats["thermal"]["mean"][0])
                                      / stats["thermal"]["std"][0])
            if not torch.isfinite(b["truth_temperature"]).all():
                raise ValueError("Incomplete thermal reference")
            result[phase].append(b)
    return result
