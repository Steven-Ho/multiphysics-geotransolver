"""Fit the ORI training mean with six fluid-only capacity variants."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

from ..__main__ import write_json
from ..data_th import FLUID, discover, positions, sampled_domain
from ..isla.model import Domain
from ..isla.tree import Tree
from ..model import GALE, mlp
from .data import digest
from .model import Geo
from .native import scores
from .report import table

NAMES = [f"{family}{variant}" for family in "GI" for variant in "ABC"]


def prepare(root, output, raw, heldout=32768, max_supervised=None):
    manifest = json.loads((root / "manifest.json").read_text())
    names = manifest["splits"]["train"]
    paths = {f"ORI_{case}.npz": path for geo, case, path, _, _ in discover(raw) if geo == "ORI"}
    for name in names:
        if digest(root / "prepared" / name) != manifest["checks"][name]:
            raise ValueError(f"Modified prepared data {name}")
    with np.load(root / "prepared" / names[0]) as sample:
        rows = np.sort(sample["fluid_id"] - 1)
        boundary = sample["fluid_boundary"]
        condition = sample["conditions"]
    spec = manifest["config"]["schema"]
    targets = []
    for name in names:
        with h5py.File(paths[name]) as f:
            zone = f["Base/HPT_S1"]
            xyz = positions(zone)
            if not targets:
                available = np.ones(len(xyz), dtype=bool)
                available[rows] = False
                rng = np.random.default_rng(42)
                extra_train = 0 if max_supervised is None else max_supervised - len(rows)
                if extra_train < 0:
                    raise ValueError("Supervision budget smaller than fixed context")
                selected = rng.choice(np.flatnonzero(available), heldout + extra_train, replace=False)
                extra = np.sort(selected[:heldout])
                ids = np.concatenate((rows, selected[heldout:], extra))
            coords, features, values = sampled_domain(zone, xyz, ids, FLUID, use_faces=True)
        with np.load(root / "prepared" / name) as sample:
            native = sample["fluid_id"] - 1
            subset, indices, sample_indices = np.intersect1d(ids, native, return_indices=True)
            if not len(subset):
                raise ValueError(f"No common raw and prepared IDs for {name}")
            np.testing.assert_allclose(coords[indices], sample["fluid_xyz"][sample_indices], rtol=0, atol=0)
            np.testing.assert_allclose(values[indices], sample["fluid_y"][sample_indices], rtol=0, atol=0)
        if not targets:
            reference = coords, features
        else:
            np.testing.assert_array_equal(coords, reference[0])
            np.testing.assert_array_equal(features, reference[1])
        targets.append(values)
    origin, length = np.asarray(spec["origin"]), spec["length_scale"]
    condition = np.asarray(condition) / spec["condition_scales"]
    # One common condition for every query. The reference is a mean field.
    x = np.column_stack(((coords-origin)/length, features,
                        np.broadcast_to(condition, (len(ids), len(condition)))))
    boundary = boundary.copy()
    boundary[:, :3] = (boundary[:, :3]-origin)/length
    boundary[:, 6] /= length**2
    target = np.mean(np.stack(targets), axis=0, dtype=np.float64)
    if not np.isfinite(target).all():
        raise ValueError("Incomplete mean-field labels")
    temporary = output / "data.tmp.npz"
    np.savez(temporary, x=x.astype("f4"), y=target.astype("f4"), ids=ids+1,
             boundary=boundary, condition=condition, context_nodes=len(rows),
             supervised_nodes=len(ids)-heldout)
    temporary.replace(output / "data.npz")


def build(name, width, depth):
    if name[0] == "I":
        return nn.ModuleDict(dict(net=Domain(18, 6, width, 24, depth, 1048576),
                                  conditions=mlp(9, width, width)))
    net = Geo(18, 6, width, 24)
    net.blocks = nn.ModuleList(GALE(width, 4, 24) for _ in range(depth))
    return nn.ModuleDict(dict(net=net))


def parameters(model):
    return sum(p.numel() for p in model.parameters())


def dimensions(name):
    base = 72 if name[0] == "G" else 54
    if name.endswith("A"):
        return base, 2
    if name.endswith("B"):
        return 2 * base, 2
    with torch.device("meta"):
        target = parameters(build(name, 2 * base, 2))
        width = min(range(16, 2*base+1, 4),
                    key=lambda w: abs(parameters(build(name, w, 4))-target))
    return width, 4


def run(root, output, name, device, epochs):
    torch.manual_seed(42)
    stats = json.loads((root / "manifest.json").read_text())["stats"]["fluid"]
    with np.load(output / "data.npz") as data:
        x, y, surface, condition = [torch.as_tensor(data[k], device=device, dtype=torch.float32)
                                    for k in ("x", "y", "boundary", "condition")]
        count = int(data["context_nodes"])
    mean, std = [x.new_tensor(stats[k]) for k in ("mean", "std")]
    target = (y[:count]-mean)/std
    width, depth = dimensions(name)
    model = build(name, width, depth).to(device)
    net = model["net"]
    trees, nearest = [], []
    for query in (x[:count], x[count:]) if name[0] == "I" else ():
        ids = cKDTree(surface[:, :3].cpu().numpy()).query(query[:, :3].cpu().numpy())[1]
        nearest.append(torch.as_tensor(ids, device=device))
        trees.append(Tree(surface, query[:, :3], 1., net.pair_budget))

    def predict(include_extra=False):
        train_x = x[:count]
        if name[0] == "I":
            hidden = net.start(surface, model["conditions"](condition))
            states = []
            for layer in range(depth):
                hidden, state = net.encode(layer, hidden, surface)
                states.append(state)
            return [net.decode(query, surface, states, nearest[i], trees[i])
                    for i, query in enumerate((train_x, x[count:]) if include_extra else (train_x,))]
        hidden, context = net.start(train_x, surface, condition)
        extra = net.embed(x[count:]) if include_extra else None
        for block in net.blocks:
            tokens, weights = block.encode(hidden, context, None)
            hidden = block.decode(hidden, tokens, weights)
            if extra is not None:
                weights = block.slicing.assignment(block.norm(extra)).softmax(dim=-1)
                extra = block.decode(extra, tokens, weights)
        return [net.head(hidden)] + ([net.head(extra)] if extra is not None else [])

    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    folder = output / name
    folder.mkdir(exist_ok=True)
    history = []
    start = perf_counter()
    for epoch in range(1, epochs+1):
        optimizer.zero_grad(set_to_none=True)
        loss = (predict()[0]-target).square().mean()
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss in {name} epoch {epoch}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(epoch=epoch, loss=loss.item()))
        if epoch == 1 or epoch % 25 == 0:
            print(name, history[-1], flush=True)
    elapsed = perf_counter()-start
    model.eval()
    with torch.no_grad():
        predictions = [(v*std+mean).cpu().numpy() for v in predict(True)]
    rows = []
    for group, truth, pred in zip(("context", "heldout"), (y[:count], y[count:]), predictions):
        rows.extend(scores(name, "ORI_train_mean", group, truth.cpu().numpy(), pred))
    write_json(folder / "history.json", history)
    write_json(folder / "summary.json", dict(model=name, width=width, depth=depth,
                                           parameters=parameters(model), updates=epochs, seconds=elapsed))
    table(folder / "fields.csv", rows)
    torch.save(model.state_dict(), folder / "final.pt")


def report(output, names=NAMES):
    import csv
    import tarfile

    rows = []
    for name in names:
        with (output / name / "fields.csv").open() as stream:
            rows.extend(csv.DictReader(stream))
    table(output / "fields.csv", rows)
    table(output / "capacity.csv", [json.loads((output / name / "summary.json").read_text())
                                    for name in names])
    archive = output.parent / (output.name + ".tar.gz")
    temporary = archive.with_suffix(".tmp")
    with tarfile.open(temporary, "w:gz") as bundle:
        files = [output / k for k in ("fields.csv", "capacity.csv")]
        files.extend(output / name / k for name in names
                     for k in ("history.json", "summary.json", "fields.csv"))
        for path in files:
            bundle.add(path, arcname=path.relative_to(output.parent), recursive=False)
    temporary.replace(archive)
    print(f"Return archive: {archive}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "train", "report"))
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--model", choices=NAMES)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.root, args.output, args.raw)
    elif args.phase == "report":
        report(args.output)
    else:
        run(args.root, args.output, args.model, torch.device(args.device), args.epochs)


if __name__ == "__main__":
    main()
