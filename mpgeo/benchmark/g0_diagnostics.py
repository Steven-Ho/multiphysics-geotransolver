"""Spatial and high-stress diagnostics for the sharded G0 mean-field checkpoint."""
import argparse
import json
from pathlib import Path
import tarfile

import numpy as np
import torch

from .. import parallel
from ..__main__ import write_json
from .g0_full_probe import forward, local_data
from .model import Benchmark, match
from .native import scores
from .report import table


@torch.no_grad()
def predict(root, probe, output, device):
    condition, batches, _ = local_data(root, probe, device)
    stats = json.loads((root / "manifest.json").read_text())["stats"]
    model = Benchmark("G0", match("G0")[0])
    state = torch.load(probe / "train/step-4000.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    rank = torch.distributed.get_rank() if parallel.active() else 0
    for domain, (x, surface, _, _, _) in batches.items():
        pred = forward(model.nets[domain], x, surface, condition)
        scale = x.new_tensor(stats[domain]["std"])
        mean = x.new_tensor(stats[domain]["mean"])
        np.save(output / f"{domain}-{rank:02d}.npy", (pred*scale+mean).cpu().numpy())
    if parallel.active():
        torch.distributed.barrier()
    if parallel.primary():
        write_json(output / "inference.json", dict(ranks=parallel.size(), step=4000,
                                                   checkpoint="step-4000.pt"))


def points_plot(path, xyz, truth, pred, label, unit, error=None, absolute=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    axes = np.argsort(np.ptp(xyz, axis=0))[-2:]
    omitted = next(i for i in range(3) if i not in axes)
    center = np.median(xyz[:, omitted])
    thickness = np.quantile(abs(xyz[:, omitted] - center), .06)
    rows = np.flatnonzero(abs(xyz[:, omitted] - center) <= thickness)
    if len(rows) > 60000:
        rows = np.sort(np.random.default_rng(42).choice(rows, 60000, replace=False))
    err = pred-truth if error is None else error
    low, high = np.quantile(np.r_[truth[rows], pred[rows]], [.01, .99])
    limit = max(float(np.quantile(abs(err[rows]), .99)), 1e-15)
    fig, panels = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for ax, values, title, cmap, vmin, vmax in zip(
            panels, (truth, pred, err), ("Reference", "Prediction", "Error"),
            ("viridis", "viridis", "magma" if absolute else "coolwarm"),
            (low, low, 0 if absolute else -limit), (high, high, limit)):
        dots = ax.scatter(xyz[rows, axes[0]], xyz[rows, axes[1]], c=values[rows], s=2,
                          cmap=cmap, vmin=vmin, vmax=vmax, linewidths=0, rasterized=True)
        ax.set(xlabel="XYZ"[axes[0]]+" (m)", ylabel="XYZ"[axes[1]]+" (m)", title=title)
        ax.set_aspect("equal")
        fig.colorbar(dots, ax=ax, label=unit)
    fig.suptitle(f"{label} | {'XYZ'[omitted]} = {center:.5g} ± {thickness:.3g} m")
    fig.savefig(path, dpi=155)
    plt.close(fig)


def report(root, probe, output):
    meta = json.loads((output / "inference.json").read_text())
    spec = json.loads((root / "manifest.json").read_text())["config"]["schema"]
    rows, bands, hotspots = [], [], []
    for domain in ("fluid", "thermal", "structural"):
        truth = np.load(probe / f"{domain}-mean.npy", mmap_mode="r")
        xyz = np.load(probe / f"{domain}-xyz.npy", mmap_mode="r")
        pred = np.concatenate([np.load(output / f"{domain}-{rank:02d}.npy")
                               for rank in range(meta["ranks"])])
        if pred.shape != truth.shape or not np.isfinite(pred).all():
            raise ValueError(f"Invalid predictions for {domain}")
        if domain == "fluid":
            rows.extend(dict(row, domain=domain) for row in scores("G0", "ORI_mean", "full", truth, pred))
        columns = {"fluid": (3, 4), "thermal": (0,), "structural": (0, 1)}[domain]
        if domain == "fluid":
            valid = np.isfinite(truth[:, :3]).all(1)
            t, p = truth[valid, :3], pred[valid, :3]
            points_plot(output / "fluid-Velocity.png", xyz[valid], np.linalg.norm(t, axis=1),
                        np.linalg.norm(p, axis=1), "Velocity magnitude", "m/s",
                        error=np.linalg.norm(p-t, axis=1), absolute=True)
        for i, name in enumerate(spec["fields"][domain]):
            valid = np.isfinite(truth[:, i])
            error = pred[valid, i].astype(float) - truth[valid, i]
            t, p = truth[valid, i].astype(float), pred[valid, i].astype(float)
            norm = np.linalg.norm(t)
            if domain != "fluid":
                rows.append(dict(model="G0", case="ORI_mean", evaluation="full", field=name,
                                 nodes=len(t), relative_l2=np.linalg.norm(error)/norm if norm else None,
                                 mae=abs(error).mean(), rmse=np.sqrt(np.mean(error**2)), domain=domain))
            if i in columns:
                scale = 1e-6 if name == "S_eqv" else 1.
                unit = "MPa" if name == "S_eqv" else spec["units"][domain][i]
                points_plot(output / f"{domain}-{name}.png", xyz[valid], t*scale, p*scale, name, unit)
            if domain != "structural":
                continue
            cuts = np.quantile(t, [.5, .9, .95, .99])
            groups = np.searchsorted(cuts, t, side="right")
            total = np.sum(error**2)
            for index, band in enumerate(("0-50", "50-90", "90-95", "95-99", "99-100")):
                chosen = groups == index
                if chosen.any():
                    e = error[chosen]
                    ref = np.linalg.norm(t[chosen])
                    bands.append(dict(field=name, percentile_band=band, nodes=len(e),
                                      mae=abs(e).mean(), rmse=np.sqrt(np.mean(e**2)),
                                      relative_l2=np.linalg.norm(e)/ref if ref else None,
                                      squared_error_share=np.sum(e**2)/total if total else None,
                                      bias=e.mean()))
            k = max(1, round(.01*len(t)))
            ref_top = np.argpartition(t, -k)[-k:]
            pred_top = np.argpartition(p, -k)[-k:]
            hotspots.append(dict(field=name, top_nodes=k,
                                 overlap=np.intersect1d(ref_top, pred_top).size/k,
                                 reference_p99=np.quantile(t, .99), predicted_p99=np.quantile(p, .99),
                                 reference_peak=t.max(), predicted_peak=p.max(),
                                 peak_distance_mm=1000*np.linalg.norm(xyz[valid][t.argmax()]-xyz[valid][p.argmax()])))
        if domain == "structural":
            valid = np.isfinite(truth).all(axis=1)
            correlation = float(np.corrcoef(truth[valid].T)[0, 1])
            write_json(output / "structure.json", dict(nodes=int(valid.sum()), stress_strain_pearson=correlation))
    for key, values in (("fields", rows), ("structural_bands", bands), ("hotspots", hotspots)):
        table(output / f"{key}.csv", values)
    archive = output.with_name(output.name + ".tar.gz")
    temp = archive.with_suffix(".tmp")
    with tarfile.open(temp, "w:gz") as bundle:
        for suffix in ("*.csv", "*.json", "*.png"):
            for path in sorted(output.glob(suffix)):
                bundle.add(path, arcname=f"{output.name}/{path.name}")
    temp.replace(archive)
    print(f"Return archive: {archive}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("predict", "report"))
    for name in ("root", "probe", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.phase == "report":
        report(args.root, args.probe, args.output)
    else:
        with parallel.runtime(args.device) as device:
            if torch.device(device).type == "cuda" and parallel.size() != 8:
                raise ValueError("GPU prediction requires eight ranks")
            predict(args.root, args.probe, args.output, torch.device(device))


if __name__ == "__main__":
    main()
