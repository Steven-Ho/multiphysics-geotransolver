"""Compare ORI fields on matching native IDs and valid labels."""
import csv
import json

import numpy as np

from ..data_th import DOMAINS


def table(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def align(case, domain, ids):
    native = case[domain + "_id"]
    order = np.argsort(native)
    rows = order[np.searchsorted(native[order], ids).clip(max=len(order)-1)]
    return rows, native[rows] == ids


def baselines(cases, d):
    target = cases[7]
    ids = target[d + "_id"]
    fields = []
    for i in range(1, 7):
        rows, found = align(cases[i], d, ids)
        y = cases[i][d + "_y"][rows].astype(float)
        xyz = cases[i][d + "_xyz"][rows]
        found &= np.linalg.norm(xyz - target[d + "_xyz"], axis=1) <= 1e-6
        y[~found] = np.nan
        fields.append(y)
    pressures = np.array([cases[i]["conditions"][2] for i in range(1, 8)], float)
    order = pressures[:5].argsort()
    p = pressures[order]
    if (np.diff(p) <= 0).any() or pressures.min() < p[0] or pressures.max() > p[-1]:
        raise ValueError("Expected distinct training pressures bracketing both holdouts")

    def interpolate(values, pressure):
        hi = np.searchsorted(p, pressure).clip(1, len(p)-1)
        ratio = (pressure - p[hi-1]) / (p[hi] - p[hi-1])
        return (1 - ratio) * values[hi-1] + ratio * values[hi]

    result = {n: np.full_like(fields[0], np.nan) for n in ("mean", "linear", "pod")}
    ranks = []
    for k, a in enumerate(np.stack(fields).transpose(2, 0, 1)):
        keep = np.isfinite(a).all(0) & np.isfinite(target[d + "_y"][:, k])
        if not keep.any():
            raise ValueError(f"No common {d} field {k} nodes")
        train = a[order][:, keep]
        mean = train.mean(0)
        u, s, v = np.linalg.svd(train - mean, full_matrices=False)
        val = interpolate(u * s, pressures[5])
        rank = min(range(len(s)), key=lambda r: np.linalg.norm(mean + val[:r] @ v[:r] - a[5, keep]))
        ranks.append(rank)
        result["mean"][keep, k] = mean
        result["linear"][keep, k] = interpolate(train, pressures[6])
        result["pod"][keep, k] = mean + interpolate(u * s, pressures[6])[:rank] @ v[:rank]
    return result, ranks


def relative(error, truth):
    norm = np.linalg.norm(truth)
    return float(np.linalg.norm(error) / norm) if norm else None


def report(root, stage, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = root / stage
    spec = json.loads((root / "manifest.json").read_text())["config"]["schema"]
    cases = {}
    for i in range(1, 8):
        with np.load(root / "prepared" / f"ORI_case{i:03}.npz") as data:
            cases[i] = {k: data[k] for k in data if k.endswith(("_id", "_xyz", "_y"))
                        or k in ("conditions", "interface_f", "interface_t", "temperature_weights")}
    target = cases[7]
    field_rows, response, costs, interface, ranks = [], [], [], [], []
    estimates = {name: {} for name in ("mean", "linear", "pod")}
    for d in DOMAINS:
        bases, selected = baselines(cases, d)
        for name, values in bases.items():
            estimates[name][d] = values
        ranks.extend(dict(domain=d, field=f, rank=r) for f, r in zip(spec["fields"][d], selected))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for name in names:
        run = folder / name
        costs.append(json.loads((run / "summary.json").read_text()))
        history = json.loads((run / "history.json").read_text())
        for ax, key in zip(axes, ("steps", "seconds")):
            if name[1:] not in DOMAINS:
                ax.plot([r[key] for r in history], [r["val"] for r in history], label=name, marker=".")
            ax.set(xlabel=key, ylabel="Validation data loss")
        with np.load(run / "ORI_case007.npz") as data:
            estimates[name] = dict(data)
        train = range(1, 6)
        nearest = min(train, key=lambda i: abs(cases[i]["conditions"][2]-target["conditions"][2]))
        for i, j in ((1, 5), (6, 2), (7, nearest)):
            with np.load(run / f"ORI_case{i:03}.npz") as a, np.load(run / f"ORI_case{j:03}.npz") as b:
                for d in a.files:
                    rows, common = align(cases[j], d, cases[i][d + "_id"])
                    common &= np.linalg.norm(cases[i][d+"_xyz"] - cases[j][d+"_xyz"][rows], axis=1) <= 1e-6
                    truth = cases[i][d+"_y"] - cases[j][d+"_y"][rows]
                    pred = a[d] - b[d][rows]
                    columns = list(enumerate(spec["fields"][d]))
                    if d == "fluid":
                        columns.append((slice(3), "Velocity"))
                    for k, field in columns:
                        valid = common & np.isfinite(truth[:, k]).reshape(len(common), -1).all(1)
                        t, y = truth[valid, k].astype(float), pred[valid, k].astype(float)
                        t, y = t.ravel(), y.ravel()
                        scale = np.linalg.norm(t) * np.linalg.norm(y)
                        response.append(dict(model=name, pair=f"{i}-{j}", domain=d, field=field,
                                             count=int(valid.sum()), relative_l2=relative(y-t, t), ratio=relative(y, t),
                                             cosine=float(t @ y / scale) if scale else None))
    axes[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(folder / "convergence.png")
    plt.close(fig)
    for name, fields in estimates.items():
        if "fluid" in fields and "thermal" in fields:
            delta = abs(fields["fluid"][target["interface_f"], 4] -
                        fields["thermal"][target["interface_t"], 0])
            delta = delta[np.isfinite(delta)]
            interface.append(dict(model=name, pairs=len(delta), mae_K=delta.mean() if len(delta) else None,
                                  max_K=delta.max() if len(delta) else None,
                                  coverage=(target["temperature_weights"].sum(1)>0).mean()))
        for d, y in fields.items():
            truth = target[d + "_y"].astype(float)
            columns = list(enumerate(spec["fields"][d]))
            if d == "fluid":
                columns.append((slice(3), "Velocity"))
            for k, field in columns:
                mask = np.isfinite(truth[:, k]) & np.isfinite(estimates["mean"][d][:, k])
                if mask.ndim == 2:
                    mask = mask.all(1)
                t, pred = truth[mask, k], y[mask, k].astype(float)
                if not len(t) or not np.isfinite(pred).all():
                    raise ValueError((name, d, field))
                diff = pred - t
                if t.ndim == 2:
                    t, pred, diff = (np.linalg.norm(a, axis=1) for a in (t, pred, diff))
                field_rows.append(dict(model=name, domain=d, field=field, nodes=len(t),
                                       mae=abs(diff).mean(), rmse=np.sqrt(np.mean(diff**2)),
                                       relative_l2=relative(diff, t), peak_error=abs(pred.max()-t.max()),
                                       p99_error=abs(np.percentile(pred,99)-np.percentile(t,99)),
                                       peak_distance_mm=1000*np.linalg.norm(
                                           target[d+"_xyz"][mask][pred.argmax()] -
                                           target[d+"_xyz"][mask][t.argmax()]),
                                       p95_error=abs(np.percentile(pred,95)-np.percentile(t,95))))
    for key, rows in (("fields", field_rows), ("response", response), ("efficiency", costs),
                      ("interface", interface), ("pod_ranks", ranks)):
        table(folder / f"{key}.csv", rows)
    lines = ["# ORI case007", "", "按共同有效节点评分。oracle 使用真温度，仅供诊断。", "",
             "|模型|域|变量|节点数|相对 L2|MAE|", "|---|---|---|---:|---:|---:|"]
    for r in field_rows:
        error = "—" if r["relative_l2"] is None else f"{r['relative_l2']:.2%}"
        lines.append(f"|{r['model']}|{r['domain']}|{r['field']}|{r['nodes']}|{error}|{r['mae']:.5g}|")
    for d, k in (("thermal", 0), ("structural", 0), ("fluid", 4)):
        main = list(names) if stage in ("geo400", "tree25") or all(n.endswith(("-T4", "-T5")) for n in names) else [n for n in names if n[1:] in ("0", "1", "3")]
        valid = np.flatnonzero(np.isfinite(estimates["mean"][d][:, k]))
        ids = valid[::max(1, len(valid)//30000)]
        xyz = target[d+"_xyz"][ids]
        axes_id = np.argsort(np.ptp(xyz, axis=0))[-2:]
        x, y = xyz[:, axes_id].T
        truth = target[d+"_y"][ids, k]
        fig, panels = plt.subplots(len(main), 3, figsize=(12, 3*len(main)), squeeze=False,
                                   constrained_layout=True)
        vmax = max(np.abs(estimates[n][d][ids, k]-truth).max() for n in main)
        for row, n in zip(panels, main):
            values = estimates[n][d][ids, k]
            for ax, data, title in zip(row, (truth, values, abs(values-truth)), ("Reference", n, "Absolute error")):
                error = title == "Absolute error"
                colors = ax.scatter(x, y, c=data, s=2, cmap="magma" if error else "viridis",
                                    vmin=0 if error else truth.min(), vmax=vmax if error else truth.max())
                ax.set(title=title, xlabel="XYZ"[axes_id[0]]+" (m)", ylabel="XYZ"[axes_id[1]]+" (m)")
                ax.set_aspect("equal")
                fig.colorbar(colors, ax=ax, label=spec["units"][d][k])
        fig.savefig(folder / f"{d}.png", dpi=130)
        plt.close(fig)
        lines.extend(["", f"### {d} · {spec['fields'][d][k]} 坐标投影", "", f"![{d}]({d}.png)"])
    (folder / "REPORT.md").write_text("\n".join(lines)+"\n\n![验证曲线](convergence.png)\n")
