"""Run with torch.distributed.run on CPU to check fluid-domain parity."""
import os

import torch

from mpgeo import parallel
from mpgeo.case import objective
from mpgeo.model import CoupledModel


def fixture():
    torch.manual_seed(123)
    x = {name: torch.randn(count, 3) for name, count in
         (("fluid", 13), ("thermal", 5), ("structural", 4))}
    labels = {name: torch.randn(len(x[name]), len(fields)) for name, fields in
              (("fluid", range(6)), ("thermal", range(1)), ("structural", range(2)))}
    labels["fluid"][7:, 0] = torch.nan
    area = torch.tensor([.25, .75, .5])
    return dict(
        x=x, labels=labels, measure={name: torch.rand(len(features)) + .1 for name, features in x.items()},
        pair=(torch.tensor([1, 7, 12]), torch.tensor([0, 4, 3])),
        area=area, interface_geometry=torch.randn(3, 7),
        temperature_map=(torch.tensor([[0], [1], [2], [4]]), torch.ones(4, 1)),
        pressure_map=(torch.tensor([0, 6, 8]), torch.tensor([1, 2, 2]), torch.randn(3, 3)),
        pressure_mean=2., pressure_scale=.5, force_scale=3., flux_scale=2.,
        flux_labels=torch.rand(3, 1),
    )


def main():
    torch.set_num_threads(1)
    domains = ("fluid", "thermal", "structural")
    widths = dict(zip(domains, (6, 1, 2)))
    stats = {name: dict(mean=[0.] * width, std=[1.] * width) for name, width in widths.items()}
    spec = dict(temperature_scale=4.)
    options = dict(interface_temperature=.25)
    models = {}
    for mode in ("independent", "interface", "direct_slice", "shared_mesh"):
        full = fixture()
        settings = dict(
            inputs=dict.fromkeys(domains, 3), outputs=widths, width=8, heads=2,
            slices=dict.fromkeys((*domains, "interface"), 3), depth=2, coupling=mode,
        )
        reference = CoupledModel(**settings)
        predicted = reference(full)
        loss = objective(predicted, full, stats, spec, options)
        loss.backward()
        models[mode] = reference, settings, predicted, loss.detach(), full

    with parallel.runtime("cpu"):
        assert parallel.size() > 1, os.environ.get("WORLD_SIZE")
        for reference, settings, predicted, ref_loss, full in models.values():
            model = CoupledModel(**settings)
            model.load_state_dict(reference.state_dict())
            selection = parallel.shard(len(full["x"]["fluid"]))
            batch = {**full, "fluid_shard": selection, "fluid_size": len(full["x"]["fluid"])}
            for key in ("x", "measure", "labels"):
                batch[key] = {**full[key], "fluid": full[key]["fluid"][selection]}
            actual = model(batch)
            loss = objective(actual, batch, stats, spec, options)
            (loss / parallel.size()).backward()
            parallel.synchronize_gradients(model)
            torch.testing.assert_close(loss, ref_loss, atol=2e-6, rtol=2e-5)
            for name, expected in predicted.items():
                if name == "fluid":
                    flow = parallel.gather_fluid(actual[name].detach(), len(expected))
                    if parallel.primary():
                        torch.testing.assert_close(flow, expected, atol=2e-6, rtol=2e-5)
                else:
                    torch.testing.assert_close(actual[name], expected, atol=2e-6, rtol=2e-5)
            for (name, first), second in zip(reference.named_parameters(), model.parameters()):
                if first.grad is None:
                    assert second.grad is None, name
                else:
                    torch.testing.assert_close(second.grad, first.grad, atol=3e-6, rtol=4e-5, msg=name)
        if parallel.primary():
            print(f"Fluid-domain parity passed for {", ".join(models)}", flush=True)


if __name__ == "__main__":
    main()
