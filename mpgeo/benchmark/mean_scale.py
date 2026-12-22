"""Fixed-context supervision and slice-count sweeps for the ORI mean field."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..__main__ import write_json
from ..isla.model import Domain
from ..isla.tree import Tree
from ..model import GALE, mlp
from .mean_field import prepare, report, parameters
from .model import Geo
from .native import scores
from .report import table

DESIGN = ((36831, 128), (131072, 128), (524288, 128), (131072, 64), (131072, 256))
NAMES = [f"{family}-{points}-{slices}" for family in "GI" for points, slices in DESIGN]


def fit(root, output, name, epochs, device, probe=False, design=None):
    import json

    family, points, slices = name.split("-")
    points, slices = map(int, (points, slices)) if design is None else design
    torch.manual_seed(42)
    with np.load(output / "data.npz") as data:
        context = int(data["context_nodes"])
        available = int(data["supervised_nodes"])
        if not context <= points <= available:
            raise ValueError("Supervision size incompatible with prepared data")
        x, y = (torch.as_tensor(np.concatenate((data[k][:points], data[k][available:])),
                                device=device, dtype=torch.float32) for k in ("x", "y"))
        surface, condition = (torch.as_tensor(data[k], device=device, dtype=torch.float32)
                              for k in ("boundary", "condition"))
    stats = json.loads((root / "manifest.json").read_text())["stats"]["fluid"]
    mean, std = (x.new_tensor(stats[k]) for k in ("mean", "std"))
    target = (y[:points]-mean)/std
    width, depth = 128, 4
    batches = [list(q.split(4096)) for q in (x[:points], x[points:])]
    trees = {}
    if family == "I":
        net = Domain(18, 6, width, slices, depth, 1048576).to(device)
        conditions = mlp(9, width, width).to(device)
        model = nn.ModuleDict(dict(net=net, conditions=conditions))
        centres = surface[:, :3].cpu().numpy()
        nearest_search = cKDTree(centres)

        def decode(query, state):
            key = query.data_ptr()
            if key not in trees:
                nearest = nearest_search.query(query[:, :3].cpu().numpy())[1]
                trees[key] = (torch.as_tensor(nearest, device=device),
                              Tree(surface, query[:, :3], 1., net.pair_budget))
            return net.decode(query, surface, state, *trees[key])

        def encode():
            hidden = net.start(surface, conditions(condition))
            states = []
            for layer in range(depth):
                hidden, state = net.encode(layer, hidden, surface)
                states.append(state)
            return states
    else:
        net = Geo(18, 6, width, slices)
        net.blocks = nn.ModuleList(GALE(width, 8, slices) for _ in range(depth))
        model = net.to(device)

        def encode():
            hidden, geometry = net.start(x[:context], surface, condition)
            states = []
            for block in net.blocks:
                tokens, weights = block.encode(hidden, geometry, None)
                hidden = block.decode(hidden, tokens, weights)
                states.append(tokens)
            return states

        def decode(query, state):
            def read(values, tokens):
                hidden = net.embed(values)
                for block, token in zip(net.blocks, tokens):
                    weights = block.slicing.assignment(block.norm(hidden)).softmax(dim=-1)
                    hidden = block.decode(hidden, token, weights)
                return net.head(hidden)
            return checkpoint(read, query, state, use_reentrant=False) if torch.is_grad_enabled() else read(query, state)

    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    history = []
    start = perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, epochs+1):
        optimizer.zero_grad(set_to_none=True)
        states = encode()
        terms = []
        offset = 0
        for query in batches[0]:
            pred = decode(query, states)
            terms.append((pred-target[offset:offset+len(query)]).square().sum())
            offset += len(query)
        loss = torch.stack(terms).sum()/target.numel()
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss {name} step {epoch}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(step=epoch, loss=loss.item()))
        if epoch == 1 or epoch % 25 == 0:
            print(name, history[-1], flush=True)
    elapsed = perf_counter()-start
    if probe:
        print(name, "probe peak bytes", torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0)
        return
    model.eval()
    with torch.no_grad():
        state = encode()
        preds = [torch.cat([decode(q, state) for q in group])*std+mean for group in batches]
    rows = []
    for group, truth, pred, features in zip(("supervised", "heldout"), (y[:points], y[points:]),
                                             preds, (x[:points], x[points:])):
        truth, pred = truth.cpu().numpy(), pred.cpu().numpy()
        rows.extend(scores(name, "ORI_train_mean", group, truth, pred))
        wall = features[:, 3].bool().cpu().numpy()
        for label, chosen in (("fsi_vertices", wall), ("other_nodes", ~wall)):
            if chosen.any():
                rows.extend(scores(name, "ORI_train_mean", group+"_"+label,
                                   truth[chosen], pred[chosen]))
    folder = output / name
    folder.mkdir(exist_ok=True)
    write_json(folder / "history.json", history)
    write_json(folder / "summary.json", dict(model=name, width=width, depth=depth, slices=slices,
                                           parameters=parameters(model), updates=epochs,
                                           supervised=points, context_nodes=context,
                                           heldout=len(y)-points, seconds=elapsed))
    table(folder / "fields.csv", rows)
    torch.save(model.state_dict(), folder / "final.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "train", "report"))
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--model", choices=NAMES)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.root, args.output, args.raw, max_supervised=524288)
    elif args.phase == "report":
        report(args.output, NAMES)
    else:
        fit(args.root, args.output, args.model, 1 if args.probe else args.epochs,
            torch.device("cuda:0"), args.probe)


if __name__ == "__main__":
    main()
