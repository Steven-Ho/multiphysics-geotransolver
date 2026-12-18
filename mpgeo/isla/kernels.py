"""Boundary kernels adapted from turbine-surrogate portable ISLA (model.py)."""
import torch
from torch import nn

EPS = 1e-12
HEADS = 8
KEY_WIDTH = 4
VALUE_WIDTH = 64
BASIS_WIDTH = 16


class KernelBasis(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(),
                                 nn.Linear(64, BASIS_WIDTH, bias=False))

    def forward(self, query, query_normal, wall, boundary, boundary_normal):
        with torch.autocast(query.device.type, enabled=False):
            delta = query[:, None] - boundary
            distance = delta.norm(dim=-1)
            radius = distance.clamp_min(EPS)
            direction = delta / radius[..., None]
            log_radius = radius.log()
            normal_dot = (query_normal @ boundary_normal.T if boundary_normal.ndim == 2
                          else (query_normal[:, None] * boundary_normal).sum(-1))
            invariants = torch.stack((
                distance, log_radius, log_radius - wall.clamp_min(EPS).log()[:, None],
                (direction * boundary_normal).sum(-1), (direction * query_normal[:, None]).sum(-1),
                normal_dot,
            ), dim=-1)
        return self.net(invariants)


class BoundaryRead(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.norm_b = nn.LayerNorm(hidden)
        self.norm_q = nn.LayerNorm(hidden)
        self.value = nn.Linear(hidden, VALUE_WIDTH)
        self.key = nn.Linear(hidden, HEADS * KEY_WIDTH, bias=False)
        self.query = nn.Linear(hidden, HEADS * KEY_WIDTH, bias=False)
        self.kernel = nn.Linear(BASIS_WIDTH, HEADS, bias=False)
        self.out = nn.Linear(VALUE_WIDTH, hidden, bias=False)
        nn.init.zeros_(self.out.weight)

    def sources(self, h):
        h = self.norm_b(h)
        return self.key(h).reshape(-1, HEADS, KEY_WIDTH), self.value(h).reshape(-1, HEADS, VALUE_WIDTH // HEADS)

    def forward(self, h, source, basis, log_measure, ids=None):
        query = self.query(self.norm_q(h)).reshape(-1, HEADS, KEY_WIDTH)
        key, value = source
        pair_logits = self.kernel(basis).float()
        with torch.autocast(h.device.type, enabled=False):
            if ids is None:
                logits = pair_logits + .5 * torch.einsum("qhd,bhd->qbh", query.float(), key.float())
                weights = torch.softmax(logits + log_measure[None, :, None], dim=1)
                state = torch.einsum("qbh,bhd->qhd", weights, value.float())
            else:
                logits = pair_logits + .5 * torch.einsum("qhd,qbhd->qbh", query.float(), key[ids].float())
                measure = log_measure[ids].masked_fill(ids < 0, -torch.inf)
                weights = torch.softmax(logits + measure[..., None], dim=1)
                state = torch.einsum("qbh,qbhd->qhd", weights, value[ids].float())
            state = state.reshape(-1, VALUE_WIDTH)
        return self.out(state.to(h.dtype))
