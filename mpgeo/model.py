"""Per-domain GALE with spatially supported interface exchange."""
import torch
from torch import nn

from . import parallel


def transfer(values, indices, weights):
    """Interpolate fields with a fixed sparse stencil, preserving value gradients."""
    return (values[indices] * weights[..., None]).sum(dim=1)


def mlp(input_width, width, output_width):
    return nn.Sequential(nn.Linear(input_width, width), nn.GELU(), nn.Linear(width, output_width))


class Slicing(nn.Module):
    def __init__(self, width, slices):
        super().__init__()
        self.assignment = nn.Linear(width, slices)
        self.values = nn.Linear(width, width)

    def forward(self, x, measure=None, sharded=False):
        weights = self.assignment(x).softmax(dim=-1)
        aggregate = weights if measure is None else measure[:, None] * weights
        mass = aggregate.sum(dim=0)
        if sharded:
            weighted_values = aggregate.T @ self.values(x)
            # A single collective preserves the same reduction order on each rank.
            reduced = parallel.sum_replicated(torch.cat((mass[:, None], weighted_values), dim=1))
            return reduced[:, 1:] / reduced[:, :1].clamp_min(1e-12), weights
        aggregate = aggregate / mass.clamp_min(1e-12)
        return aggregate.T @ self.values(x), weights


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.query = nn.LayerNorm(width)
        self.context = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)

    def forward(self, query, context):
        key = self.context(context)
        return self.attention(self.query(query), key, key, need_weights=False)[0]


class GALE(nn.Module):
    def __init__(self, width, heads, slices):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.slicing = Slicing(width, slices)
        self.physics = Attention(width, heads)
        self.geometry = Attention(width, heads)
        self.mix = nn.Parameter(torch.zeros(()))
        self.projection = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), mlp(width, 2 * width, width))

    def encode(self, nodes, context, measure, sharded=False):
        z, weights = self.slicing(self.norm(nodes), measure, sharded)
        gate = self.mix.sigmoid()
        return z + gate * self.physics(z, z) + (1 - gate) * self.geometry(z, context), weights

    def decode(self, nodes, z, weights):
        nodes = nodes + self.projection(weights @ z)
        return nodes + self.ff(nodes)


class Domain(nn.Module):
    def __init__(self, n_in, n_out, width, heads, slices, depth):
        super().__init__()
        self.embedding = mlp(n_in, width, width)
        self.geometry = mlp(n_in, width, width)
        self.context = Slicing(width, slices)
        self.blocks = nn.ModuleList(GALE(width, heads, slices) for _ in range(depth))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, n_out))

    def encode(self, features, measure, sharded=False):
        return self.embedding(features), self.context(self.geometry(features), measure, sharded)[0]

    def forward(self, features, measure, sharded=False):
        nodes, context = self.encode(features, measure, sharded)
        for block in self.blocks:
            nodes = block.decode(nodes, *block.encode(nodes, context, measure, sharded))
        return self.output(nodes)


class Interface(nn.Module):
    def __init__(self, width, heads, slices):
        super().__init__()
        self.nodes = mlp(3 * width + 7, width, width)
        self.slice = Slicing(width, slices)
        self.fluid = Attention(width, heads)
        self.thermal = Attention(width, heads)
        self.internal = Attention(width, heads)
        self.return_f = Attention(width, heads)
        self.return_t = Attention(width, heads)
        self.gate = nn.Parameter(torch.full((2,), -2.0))

    def forward(self, fluid_interface, thermal_interface, geometry, zf, zt, previous, area):
        prior = torch.zeros_like(fluid_interface) if previous is None else previous
        previous = prior + self.nodes(torch.cat(
            [fluid_interface, thermal_interface, prior, geometry], dim=-1
        ))
        interface, weights = self.slice(previous, area)
        interface = interface + self.fluid(interface, zf) + self.thermal(interface, zt)
        interface = interface + self.internal(interface, interface)
        gate_f, gate_t = self.gate.sigmoid()
        return (zf + gate_f * self.return_f(zf, interface),
                zt + gate_t * self.return_t(zt, interface), previous + weights @ interface)


class CoupledModel(nn.Module):
    def __init__(self, inputs, outputs, *, width, heads, slices, depth, coupling="interface",
                 legacy_root=None, global_dim=None):
        super().__init__()
        if coupling not in {"interface", "independent", "legacy_geo", "shared_mesh", "direct_slice"} or depth < 1:
            raise ValueError("Expected positive depth and a supported coupling mode")
        self.coupling = coupling
        if coupling == "shared_mesh":
            self.shared = Domain(max(inputs.values()) + 3, width, width, heads, slices["fluid"], depth)
            self.heads = nn.ModuleDict({name: nn.Linear(width, count) for name, count in outputs.items()})
            self.input_width = max(inputs.values())
            return
        if coupling == "direct_slice":
            self.fluid_cross = nn.ModuleList(Attention(width, heads) for _ in range(depth))
            self.thermal_cross = nn.ModuleList(Attention(width, heads) for _ in range(depth))
        if coupling == "legacy_geo":
            from .legacy_geo import LegacyGeoDomain
            if not legacy_root or not global_dim:
                raise ValueError("The legacy GeoTransolver baseline needs a source root and global feature count")
            options = dict(root=legacy_root, global_dim=global_dim, width=width, heads=heads, depth=depth)
            self.fluid = LegacyGeoDomain(inputs["fluid"], outputs["fluid"], slices=slices["fluid"], **options)
            self.thermal = LegacyGeoDomain(inputs["thermal"], outputs["thermal"], slices=slices["thermal"], **options)
        else:
            self.fluid = Domain(inputs["fluid"], outputs["fluid"], width, heads, slices["fluid"], depth)
            self.thermal = Domain(inputs["thermal"], outputs["thermal"], width, heads, slices["thermal"], depth)
        self.structural = Domain(inputs["structural"] + 6, outputs["structural"],
                                 width, heads, slices["structural"], depth)
        if coupling == "interface":
            self.interface = nn.ModuleList(Interface(width, heads, slices["interface"]) for _ in range(depth))
            self.flux = nn.Linear(width, 1)

    def forward_upstream(self, batch):
        x = batch["x"]
        if self.coupling == "legacy_geo":
            if parallel.active():
                raise ValueError("Use turbine-surrogate to domain-parallelize its legacy GeoTransolver")
            return {"fluid": self.fluid(x["fluid"]), "thermal": self.thermal(x["thermal"])}, None
        measure = batch["measure"]
        sharded = parallel.active()
        f, cf = self.fluid.encode(x["fluid"], measure["fluid"], sharded)
        t, ct = self.thermal.encode(x["thermal"], measure["thermal"])
        state = None
        pair = batch["pair"]
        for index, (fluid, thermal) in enumerate(zip(self.fluid.blocks, self.thermal.blocks)):
            zf, wf = fluid.encode(f, cf, measure["fluid"], sharded)
            zt, wt = thermal.encode(t, ct, measure["thermal"])
            if self.coupling == "interface" and len(pair[0]):
                zf, zt, state = self.interface[index](
                    parallel.take_fluid(f, pair[0], batch.get("fluid_shard")), t[pair[1]],
                    batch["interface_geometry"], zf, zt, state, batch["area"]
                )
            if self.coupling == "direct_slice":
                zf, zt = (zf + self.fluid_cross[index](zf, zt),
                          zt + self.thermal_cross[index](zt, zf))
            f = fluid.decode(f, zf, wf)
            t = thermal.decode(t, zt, wt)
        return {"fluid": self.fluid.output(f), "thermal": self.thermal.output(t)}, state

    def forward(self, batch):
        x, measure, area = batch["x"], batch["measure"], batch["area"]
        if self.coupling == "shared_mesh":
            names = tuple(self.heads)
            features = []
            for index, name in enumerate(names):
                domain = x[name]
                tag = domain.new_zeros((len(domain), len(names)))
                tag[:, index] = 1
                features.append(torch.cat((nn.functional.pad(domain, (0, self.input_width - domain.shape[1])), tag), dim=1))
            nodes = torch.cat(features)
            sharded = parallel.active()
            measure_for_slicing = None
            if sharded:
                # The solid meshes are replicated. Count each solid node once
                # across the collective while retaining its local predictions.
                measure_for_slicing = nodes.new_ones(len(nodes))
                measure_for_slicing[len(x["fluid"]):] = 1 / parallel.size()
            encoded = self.shared(nodes, measure_for_slicing, sharded)
            prediction = {name: self.heads[name](part) for name, part in zip(
                names, encoded.split([len(part) for part in features])
            )}
            state = None
        else:
            prediction, state = self.forward_upstream(batch)
        indices, weights = batch["temperature_map"]
        mapped = transfer(prediction["thermal"][:, :1], indices, weights)
        prediction["mapped_temperature"] = mapped
        valid = (weights.sum(dim=1, keepdim=True) > 0).to(mapped.dtype)
        force = mapped.new_zeros((len(mapped), 3))
        has_force = mapped.new_zeros((len(mapped), 1))
        if batch["pressure_map"] is not None:
            source, target, coefficients = batch["pressure_map"]
            pressure = parallel.take_fluid(prediction["fluid"][:, 3:4], source, batch.get("fluid_shard"))
            pressure = pressure * batch["pressure_scale"] + batch["pressure_mean"]
            force = force.index_add(0, target, pressure * coefficients)
            has_force[target] = 1
        prediction["force"] = force
        structural_x = torch.cat((x["structural"], mapped, valid, force / batch["force_scale"], has_force), dim=1)
        if self.coupling != "shared_mesh":
            prediction["structural"] = self.structural(structural_x, measure["structural"])
        if state is not None and area is not None:
            flux = self.flux(state) * batch["flux_scale"]
            power = area[:, None] * flux
            prediction.update(heat_flux=flux, fluid_power=-power, thermal_power=power)
        return prediction
