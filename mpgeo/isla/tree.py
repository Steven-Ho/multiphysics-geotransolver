"""Area-weighted two-level boundary reads, adapted from the CR15 portable ISLA."""
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn.functional import normalize


class Tree:
    """Cache only static geometry. Pool the current layer's keys and values on every pass."""

    def __init__(self, surface, query, theta, budget):
        xyz = surface[:, :3].cpu().numpy()
        roles = surface[:, 7:].argmax(1).cpu().numpy()
        leaves = []
        for role in np.unique(roles):
            indices = np.flatnonzero(roles == role)
            pending = [cKDTree(xyz[indices], leafsize=32).tree]
            while pending:
                node = pending.pop()
                if node.split_dim < 0:
                    leaves.append(indices[node.indices])
                else:
                    pending.extend((node.lesser, node.greater))
        owner = np.empty(len(xyz), dtype=np.int64)
        for i, leaf in enumerate(leaves):
            owner[leaf] = i
        self.owner = torch.as_tensor(owner, device=surface.device)
        area = surface[:, 6]
        mass = area.new_zeros(len(leaves)).index_add_(0, self.owner, area)
        self.weight = area / mass[self.owner]
        self.count = len(leaves)
        centres = self.pool(surface[:, :3])
        normals = normalize(self.pool(surface[:, 3:6]), dim=1)
        pooled = torch.cat((centres, normals, mass[:, None]), dim=1)
        self.geometry = torch.cat((surface[:, :7], pooled))
        centres = centres.cpu().numpy()
        radii = np.zeros(len(leaves))
        np.maximum.at(radii, owner, np.linalg.norm(xyz - centres[owner], axis=1))
        # Group similar row lengths to bound padding and restore the original order at output.
        rows = []
        sizes = np.array([len(leaf) for leaf in leaves])
        for points in query.cpu().numpy().reshape(-1, 3):
            near = radii >= theta * np.linalg.norm(centres - points, axis=1)
            rows.append(np.flatnonzero(near))
        lengths = np.array([len(leaves) + (sizes[row] - 1).sum() for row in rows])
        order = np.argsort(-lengths, kind="stable")
        self.restore = torch.as_tensor(np.argsort(order), device=surface.device)
        self.blocks = []
        self.mean = float(lengths.mean())
        self.maximum = int(lengths.max())
        start = 0
        while start < len(order):
            width = int(lengths[order[start]])
            batch = order[start:start + max(1, budget // width)]
            ids = np.full((len(batch), width), -1, dtype=np.int32)
            for j, index in enumerate(batch):
                near = rows[index]
                far = np.ones(len(leaves), dtype=bool)
                far[near] = False
                values = np.concatenate([np.flatnonzero(far) + len(xyz), *(leaves[k] for k in near)])
                ids[j, :len(values)] = values
            self.blocks.append((torch.as_tensor(batch, device=surface.device),
                                torch.as_tensor(ids, device=surface.device)))
            start += len(batch)

    def pool(self, values):
        scale = self.weight.reshape(-1, *([1] * (values.ndim - 1)))
        return values.new_zeros((self.count, *values.shape[1:])).index_add(0, self.owner, values * scale)

    def extend(self, states):
        return [(state, tuple(torch.cat((v, self.pool(v))) for v in sources))
                for state, sources in states]
