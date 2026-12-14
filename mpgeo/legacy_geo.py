"""Use the same portable GeoTransolver implementation as turbine-surrogate."""
import importlib
from pathlib import Path
import sys

from torch import nn


class LegacyGeoDomain(nn.Module):
    def __init__(self, input_width, output_width, *, root, global_dim, width, heads, slices, depth):
        super().__init__()
        vendor = Path(root) / "tfai/models/_vendor"
        source = vendor / "geotransolver2" / "__init__.py"
        if not source.is_file():
            raise FileNotFoundError(f"Expected turbine-surrogate portable GeoTransolver at {source}")
        sys.path.insert(0, str(vendor))
        try:
            backend = importlib.import_module("geotransolver2")
        finally:
            sys.path.pop(0)
        if Path(backend.__file__).resolve() != source.resolve():
            raise RuntimeError(f"Imported unexpected GeoTransolver source: {backend.__file__}")
        self.global_dim = global_dim
        self.model = backend.GeoTransolver(
            functional_dim=input_width - global_dim, out_dim=output_width,
            geometry_dim=3, global_dim=global_dim, n_layers=depth, n_hidden=width,
            n_head=heads, slice_num=slices, mlp_ratio=2, dropout=0., use_te=False,
            include_local_features=True, radii=[0.05, 0.25], neighbors_in_radius=[8, 32],
            n_hidden_local=16,
        )

    def forward(self, features):
        xyz = features[None, :, :3].contiguous()
        return self.model(
            features[None, :, :-self.global_dim].contiguous(),
            local_positions=xyz, geometry=xyz,
            global_embedding=features[None, :1, -self.global_dim:].contiguous(),
        ).squeeze(0)
