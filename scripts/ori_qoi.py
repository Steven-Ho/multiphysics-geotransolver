"""Case-level ORI QoI baselines evaluated on the field models' prepared grids."""
import json

import numpy as np
import torch

from torch import nn


QOIS = ("thermal_max_K", "thermal_p95_K", "structural_stress_p95_Pa")


def quantities(temperature, stress, temperature_valid, stress_valid):
    return np.array([temperature[temperature_valid].max(),
                     np.quantile(temperature[temperature_valid], 0.95),
                     np.quantile(stress[stress_valid], 0.95)])


def evaluate_qoi(prepared, root, modes, epochs, config, device):
    splits = json.loads((prepared / "splits.json").read_text())
    names = splits["train"] + splits["val"] + splits["test"]
    inputs, targets, field_estimates = [], [], []
    for name in names:
        with np.load(prepared / name) as case:
            temperature = case["thermal_y"][:, 0]
            stress = case["structural_y"][:, 0]
            thermal_valid, stress_valid = np.isfinite(temperature), np.isfinite(stress)
            if not (thermal_valid.any() and stress_valid.any()):
                raise ValueError(f"Missing valid QoI labels in {name}")
            inputs.append(case["conditions"] / config["schema"]["condition_scales"])
            targets.append(quantities(temperature, stress, thermal_valid, stress_valid))
        if name not in splits["train"]:
            for mode in modes:
                with np.load(root / mode / "prediction" / name) as prediction:
                    estimate = quantities(prediction["thermal_prediction"][:, 0],
                                          prediction["structural_prediction"][:, 0],
                                          thermal_valid, stress_valid)
                field_estimates.append((mode, name, estimate))
    x = torch.tensor(np.stack(inputs), dtype=torch.float32, device=device)
    y = torch.tensor(np.stack(targets), dtype=torch.float32, device=device)
    train_end = len(splits["train"])
    val_end = train_end + len(splits["val"])
    mean = y[:train_end].mean(0)
    scale = y[:train_end].std(0, unbiased=False)
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    normalized = (y - mean) / scale
    torch.manual_seed(config["seed"])
    model = nn.Sequential(nn.Linear(x.shape[1], 8), nn.GELU(), nn.Linear(8, y.shape[1])).to(device)
    lr = config["training"]["learning_rate"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    best = float("inf")
    output = root / "qoi_mlp"
    output.mkdir()
    checkpoint = output / "best.pt"
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = (model(x[:train_end]) - normalized[:train_end]).square().mean()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            val = (model(x[train_end:val_end]) - normalized[train_end:val_end]).square().mean().item()
        if not np.isfinite(val):
            raise ValueError("Nonfinite QoI validation loss")
        if val < best:
            best = val
            best_epoch = epoch
            torch.save(dict(model=model.state_dict(), mean=mean, scale=scale, epoch=epoch,
                            condition_scales=config["schema"]["condition_scales"], qois=QOIS), checkpoint)
        print(f"mpgeo qoi_mlp epoch={epoch}/{epochs} step={epoch} train={loss.item():.7g} "
              f"val={val:.7g} lr={lr:.4g} best_epoch={best_epoch}", flush=True)
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device)["model"])
    with torch.no_grad():
        predicted = (model(x[train_end:]) * scale + mean).cpu().numpy()
    for name, estimate in zip(names[train_end:], predicted):
        field_estimates.append(("qoi_mlp", name, estimate))
        field_estimates.append(("qoi_train_mean", name, mean.cpu().numpy()))
    truth = dict(zip(names, targets))
    return [
        dict(model=mode, case=name, split="val" if name in splits["val"] else "test",
             metric=metric, target=float(target), prediction=float(value),
             absolute_error=float(abs(value - target)),
             relative_error=float(abs(value - target) / abs(target)) if target else None)
        for mode, name, estimate in field_estimates
        for metric, target, value in zip(QOIS, truth[name], estimate)
    ]
