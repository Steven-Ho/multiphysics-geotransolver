"""Multi-domain ISLA for fixed Data_TH geometries."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .. import parallel
from ..model import Attention, Slicing, mlp, transfer
from .blocks import _SliceBlock
from .kernels import BoundaryRead, KernelBasis, EPS


class Domain(nn.Module):
    def __init__(self, inputs, outputs, width, slices, depth, pair_budget):
        super().__init__()
        self.seed = mlp(13 + width, width, width)
        self.query = mlp(inputs + 1, width, width)
        self.blocks = nn.ModuleList(_SliceBlock(width, slices, 0) for _ in range(depth))
        self.reads = nn.ModuleList(BoundaryRead(width) for _ in range(depth))
        self.basis = KernelBasis()
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, outputs))
        self.pair_budget = pair_budget
        self.recompute = True

    def start(self, surface, condition):
        return self.seed(torch.cat((surface, condition.expand(len(surface), -1)), -1))

    def encode(self, layer, hidden, surface):
        r, normals, log_area = surface[:, :3], surface[:, 3:6], surface[:, 6].log()
        directions = r.new_empty(1, len(r), 0, 3)
        h, state = self.blocks[layer](hidden[None], log_area[None, :, None], r[None],
                                      normals[None], directions, EPS, slices=True)
        return h[0], (state, self.reads[layer].sources(h[0]))

    def read_chunk(self, x, surface, states, nearest=None, ids=None):
        # Sampled patches need not be closed. Use nearest retained centroid, no winding sign.
        q, r, normals = x[:, :3], surface[:, :3], surface[:, 3:6]
        with torch.no_grad():
            if nearest is None:
                distance, nearest = torch.cdist(q, r, compute_mode="donot_use_mm_for_euclid_dist").min(1)
            else:
                distance = (q - r[nearest]).norm(dim=1)
            normal = normals[nearest]
        if ids is not None:
            r, normals = r[ids], normals[ids]
        basis = self.basis(q, normal, distance, r, normals)
        h = self.query(torch.cat((x, distance[:, None]), -1))
        directions = q.new_empty(1, len(q), 0, 3)
        for block, read, (state, sources) in zip(self.blocks, self.reads, states):
            h = block.read(h[None], state, q[None], normal[None], directions, EPS)[0]
            h = h + read(h, sources, basis, surface[:, 6].log(), ids)
        return self.head(h)

    def decode(self, x, surface, states, nearest=None, tree=None):
        if tree is not None:
            states = tree.extend(states)
            surface = tree.geometry
            blocks = tree.blocks
        else:
            chunk = max(1, self.pair_budget // len(surface))
            blocks = ((slice(i, i + chunk), None) for i in range(0, len(x), chunk))
        pieces = []
        for rows, ids in blocks:
            args = (x[rows], surface, states, None if nearest is None else nearest[rows],
                    None if ids is None else ids.long())
            if self.recompute and torch.is_grad_enabled():
                pieces.append(checkpoint(self.read_chunk, *args, use_reentrant=False))
            else:
                pieces.append(self.read_chunk(*args))
        output = torch.cat(pieces)
        return output if tree is None else output[tree.restore]


class Exchange(nn.Module):
    def __init__(self, width, heads, slices):
        super().__init__()
        self.local = mlp(2 * width + 7, width, width)
        self.pool = Slicing(width, slices)
        self.attend = Attention(width, heads)
        self.updates = nn.ModuleList(nn.Linear(width, 2 * width) for _ in range(2))

    def forward(self, f, t, batch):
        boundary = batch["boundary"]
        i, j = boundary["f"], boundary["t"]
        if not len(i):
            raise ValueError("CHT requires paired FSI vertices")
        z = self.local(torch.cat((f[i], t[j], batch["interface_geometry"]), -1))
        tokens, weights = self.pool(z, batch["area"])
        message = z + weights @ self.attend(tokens, tokens)
        result = []
        for h, ids, update in zip((f, t), (i, j), self.updates):
            value, gate = update(message).chunk(2, -1)
            # Several vertices can refer to one triangle. Average their messages.
            total = torch.zeros_like(h).index_add(0, ids, gate.sigmoid() * value)
            count = h.new_zeros(len(h)).index_add(0, ids, h.new_ones(len(ids)))
            result.append(h + total / count.clamp_min(1)[:, None])
        return result


class MultiPhysicsISLA(nn.Module):
    def __init__(self, inputs, outputs, *, width, heads, slices, depth, coupling="cht",
                 query_chunk_pairs=65536, condition_dim=9):
        super().__init__()
        if coupling not in ("independent", "sequential", "cht", "full"):
            raise ValueError(f"Unknown ISLA mode {coupling}")
        if depth < 1 or query_chunk_pairs < 1:
            raise ValueError("Positive depth and query_chunk_pairs required")
        self.coupling = coupling
        self.depth = depth
        self.domains = nn.ModuleDict()
        self.conditions = nn.ModuleDict()
        self.exchange = nn.ModuleList()
        if coupling in ("cht", "full"):
            self.exchange.extend(Exchange(width, heads, slices["interface"]) for _ in range(depth))
        for domain, size in inputs.items():
            extra = 0
            if domain == "structural" and coupling != "independent":
                extra = 6 if coupling == "full" else 2
                self.volume = Slicing(width, slices["volume"])
                self.volume_seed = mlp(3 + extra, width, width)
                self.fuse = Attention(width, heads)
            self.conditions[domain] = mlp(condition_dim, width, width)
            self.domains[domain] = Domain(size + extra, outputs[domain], width, slices[domain],
                                          depth, query_chunk_pairs)

    def forward(self, batch):
        b, x = batch["boundary"], batch["x"]
        if not b:
            raise ValueError("Run prepare with model.backbone=isla to build boundary faces")
        h = {d: net.start(b[d], self.conditions[d](batch["conditions"]))
             for d, net in self.domains.items()}
        states = {d: [] for d in h}
        for layer in range(self.depth):
            if self.exchange:
                h["fluid"], h["thermal"] = self.exchange[layer](h["fluid"], h["thermal"], batch)
            for d in ("fluid", "thermal"):
                h[d], state = self.domains[d].encode(layer, h[d], b[d])
                states[d].append(state)
        out = {d: self.domains[d].decode(x[d], b[d], states[d]) for d in ("fluid", "thermal")}
        indices, weights = batch["temperature_map"]
        mapped = transfer(out["thermal"], indices, weights)
        out["mapped_temperature"] = mapped
        d = "structural"
        query = x[d]
        if self.coupling != "independent":
            features = [mapped, (weights.sum(1, keepdim=True) > 0).to(mapped)]
            if self.coupling == "full":
                if batch["pressure_map"] is None or not len(batch["pressure_map"][0]):
                    raise ValueError("I3 requires an assembled pressure operator")
                src, dst, coef = batch["pressure_map"]
                p = parallel.take_fluid(out["fluid"][:, 3:4], src, batch["fluid_shard"])
                force = mapped.new_zeros(len(mapped), 3)
                force.index_add_(0, dst, (p * batch["pressure_scale"] + batch["pressure_mean"]) * coef)
                out["force"] = force
                features.extend([force / batch["force_scale"], torch.zeros_like(mapped).index_fill_(0, dst, 1)])
            volume = self.volume_seed(torch.cat([query[:, :3], *features], -1))
            tokens, _ = self.volume(volume, batch["measure"][d])
            h[d] = h[d] + self.fuse(h[d], tokens)
            query = torch.cat([query, *features], -1)
        for layer in range(self.depth):
            h[d], state = self.domains[d].encode(layer, h[d], b[d])
            states[d].append(state)
        out[d] = self.domains[d].decode(query, b[d], states[d])
        return out
