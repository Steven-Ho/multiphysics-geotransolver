"""Matched Data_TH models with a common interface and structural conditioning."""
from time import perf_counter

import torch
from torch import nn

from .. import parallel
from ..data_th import DOMAINS
from ..model import GALE, Slicing, Attention, mlp, transfer
from ..isla.tree import Tree
from ..isla.model import Exchange, Domain as BoundaryDomain

MAIN = ("0", "1", "3")
MODES = (*MAIN, "loss", "exchange", "local", "oracle", *DOMAINS)
INPUT = dict(zip(DOMAINS, (18, 18, 12)))
OUTPUT = dict(zip(DOMAINS, (6, 1, 2)))
SLICES = dict(zip(DOMAINS, (24, 16, 16)))


class Geo(nn.Module):
    def __init__(self, size, count, width, slices):
        super().__init__()
        self.embed = mlp(size, width, width)
        self.surface = mlp(13 + 9, width, width)
        self.context = Slicing(width, slices)
        self.blocks = nn.ModuleList(GALE(width, 4, slices) for _ in range(2))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, count))

    def start(self, x, surface, conditions):
        features = torch.cat((surface, conditions.expand(len(surface), -1)), 1)
        context, _ = self.context(self.surface(features), surface[:, 6])
        return self.embed(x), context


class Benchmark(nn.Module):
    def __init__(self, name, width, pairs=1048576, recompute=True):
        super().__init__()
        self.theta = 0.
        self.cache_tree = False
        self.profile_tree = False
        self.tree_build_seconds = 0.
        self.mode = name[1:]
        if name[0] not in "GI" or self.mode not in MODES:
            raise ValueError(name)
        self.isla = name[0] == "I"
        self.fields = (self.mode,) if self.mode in DOMAINS else DOMAINS
        self.use_temperature = self.mode not in ("0", *DOMAINS)
        self.nets = nn.ModuleDict()
        self.conditions = nn.ModuleDict()
        for d in self.fields:
            args = (INPUT[d] + (2 if d == "structural" and self.use_temperature else 0),
                    OUTPUT[d], width, SLICES[d])
            if self.isla:
                self.nets[d] = BoundaryDomain(*args, 2, pairs)
                self.nets[d].recompute = recompute
                self.conditions[d] = mlp(9, width, width)
            else:
                self.nets[d] = Geo(*args)
        self.exchange = nn.ModuleList()
        if self.mode in ("3", "exchange"):
            self.exchange.extend(Exchange(width, 4, 8) for _ in range(2))
        if self.use_temperature and self.mode != "local":
            self.volume_seed = mlp(5, width, width)
            self.volume = Slicing(width, 16)
            self.fuse = Attention(width, 4)

    def group(self, batch, queries, volume=None):
        surface = batch["boundary"]
        hidden, states = {}, {}
        for d, x in queries.items():
            net = self.nets[d]
            if self.isla:
                hidden[d] = net.start(surface[d], self.conditions[d](batch["conditions"]))
                states[d] = []
            else:
                hidden[d], states[d] = net.start(x, surface[d], batch["conditions"])
            if volume is not None:
                hidden[d] = hidden[d] + self.fuse(hidden[d], volume)
        for layer in range(2):
            if self.exchange and "fluid" in queries:
                f, t = batch["pair"]
                if not self.isla and parallel.active():
                    # Read each paired vertex on its owner and write its update back locally.
                    selection = batch["fluid_shard"]
                    nodes = hidden["fluid"]
                    paired = parallel.take_fluid(nodes, f, selection)
                    ids = torch.arange(len(f), device=f.device)
                    context = dict(batch, boundary={"f": ids, "t": t})
                    updated, hidden["thermal"] = self.exchange[layer](paired, hidden["thermal"], context)
                    owned = (f >= selection.start) & (f < selection.stop)
                    hidden["fluid"] = nodes.index_add(0, f[owned] - selection.start,
                                                       (updated - paired)[owned])
                else:
                    context = batch if self.isla else dict(batch, boundary={"f": f, "t": t})
                    hidden["fluid"], hidden["thermal"] = self.exchange[layer](
                        hidden["fluid"], hidden["thermal"], context)
            for d in queries:
                net = self.nets[d]
                if self.isla:
                    hidden[d], state = net.encode(layer, hidden[d], surface[d])
                    states[d].append(state)
                else:
                    block = net.blocks[layer]
                    tokens, weights = block.encode(
                        hidden[d], states[d], batch["measure"][d], d == "fluid" and parallel.active())
                    hidden[d] = block.decode(hidden[d], tokens, weights)
        if self.isla:
            outputs = {}
            for d, x in queries.items():
                tree = None
                net = self.nets[d]
                if self.theta:
                    key = (d, self.theta, net.pair_budget)
                    cache = batch.setdefault("trees", {})
                    tree = cache.get(key) if self.cache_tree else None
                    if tree is None:
                        if self.profile_tree:
                            if x.is_cuda:
                                torch.cuda.synchronize(x.device)
                            start = perf_counter()
                        tree = Tree(surface[d], x[:, :3].detach(), self.theta, net.pair_budget)
                        if self.profile_tree:
                            if x.is_cuda:
                                torch.cuda.synchronize(x.device)
                            self.tree_build_seconds += perf_counter() - start
                        if self.cache_tree:
                            cache[key] = tree
                    batch.setdefault("reads", {})[d] = (tree.mean, tree.maximum)
                outputs[d] = net.decode(x, surface[d], states[d], batch["nearest"][d], tree)
            return outputs
        return {d: self.nets[d].head(hidden[d]) for d in queries}

    def forward(self, batch):
        x = batch["x"]
        if len(self.fields) == 1:
            return self.group(batch, {self.mode: x[self.mode]})
        result = self.group(batch, {d: x[d] for d in ("fluid", "thermal")})
        q = x["structural"]
        tokens = None
        if self.use_temperature:
            temperature = batch["truth_temperature"] if self.mode == "oracle" else result["thermal"]
            shards = batch.get("query_shards", {})
            if "thermal" in shards:
                temperature = parallel.gather_queries(temperature, *shards["thermal"])
            ids, weights = batch["temperature_map"]
            mapped = transfer(temperature, ids, weights)
            valid = weights.sum(1, keepdim=True) > 0
            q = torch.cat((q, mapped, valid.to(mapped)), 1)
            if self.mode != "local":
                inputs = torch.cat((q[:, :3], q[:, -2:]), 1)
                tokens, _ = self.volume(self.volume_seed(inputs), batch["measure"]["structural"],
                                        "structural" in shards)
        result.update(self.group(batch, {"structural": q}, tokens))
        return result


def match(name):
    # Count on meta tensors to keep the training RNG and GPU untouched.
    with torch.device("meta"):
        def count(width):
            return sum(p.numel() for p in Benchmark(name, width).parameters())
        step = 2 if name in ("I0", "Ilocal") else 4
        lo, hi = 1, 160 // step
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if count(mid * step) < 500000:
                lo = mid
            else:
                hi = mid
        width = min((step * lo, step * hi), key=lambda w: abs(count(w) - 500000))
        total = count(width)
        if not 475000 <= total <= 525000:
            raise ValueError((name, width, total))
        return width, total
