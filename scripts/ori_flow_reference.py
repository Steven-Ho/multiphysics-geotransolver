"""ORI flow metrics following the turbine-surrogate Data_TH evaluation convention."""
from contextlib import ExitStack
from pathlib import Path

import numpy as np


def evaluate_flow(prepared, predictions=None):
    """Evaluate five flow fields and backpressure response on common native node IDs."""
    with ExitStack() as context:
        cases = {
            number: context.enter_context(np.load(Path(prepared) / f"ORI_case{number:03}.npz"))
            for number in range(1, 8)
        }
        inferred = {} if predictions is None else {
            number: context.enter_context(np.load(Path(predictions) / f"ORI_case{number:03}.npz"))
            for number in (1, 2, 5, 6, 7)
        }

        def pressure(number):
            return float(cases[number]["conditions"][2])

        def match(numbers, model):
            ids = cases[numbers[0]]["fluid_id"]
            datasets = [cases[number] for number in numbers]
            if model:
                datasets += [inferred[number] for number in numbers]
            for dataset in datasets:
                ids = np.intersect1d(ids, dataset["fluid_id"])
            if not len(ids):
                raise ValueError(f"No common native flow nodes for ORI cases {numbers}")
            reference_xyz = select(cases[numbers[0]], "fluid_xyz", ids)
            for dataset in datasets:
                if not np.array_equal(select(dataset, "fluid_xyz", ids), reference_xyz):
                    raise ValueError(f"ORI native node coordinates differ for cases {numbers}")
            return ids

        def states(target, anchors):
            ids = match((target, *anchors), model=False)
            actual = select(cases[target], "fluid_y", ids)[:, :5].astype(np.float64)
            if inferred:
                estimated = select(inferred[target], "fluid_prediction", ids)[:, :5].astype(np.float64)
            else:
                low, high = anchors
                a = select(cases[low], "fluid_y", ids)[:, :5].astype(np.float64)
                b = select(cases[high], "fluid_y", ids)[:, :5].astype(np.float64)
                weight = (pressure(target) - pressure(low)) / (pressure(high) - pressure(low))
                estimated = a + weight * (b - a)
            return actual, estimated, len(cases[target]["fluid_id"])

        training = sorted(range(1, 6), key=pressure)
        flow = []
        for target in (6, 7):
            low, high = next((a, b) for a, b in zip(training, training[1:])
                             if pressure(a) < pressure(target) < pressure(b))
            actual, estimated, count = states(target, (low, high))
            error = np.square(estimated - actual).sum(axis=0)
            energy = np.square(actual).sum(axis=0)
            flow.append(dict(
                case=f"case{target:03}", nodes=len(actual), coverage=len(actual) / count,
                velocity_vector_relative_l2=ratio(error[:3].sum(), energy[:3].sum()),
                pressure_rmse_Pa=float(np.sqrt(error[3] / len(actual))),
                pressure_relative_l2=ratio(error[3], energy[3]),
                temperature_rmse_K=float(np.sqrt(error[4] / len(actual))),
                temperature_relative_l2=ratio(error[4], energy[4]),
            ))

        response = []
        if inferred:
            for high, low in ((1, 5), (6, 2)):
                ids = match((high, low), model=True)
                actual = (select(cases[high], "fluid_y", ids)[:, :3].astype(np.float64)
                          - select(cases[low], "fluid_y", ids)[:, :3])
                predicted = (select(inferred[high], "fluid_prediction", ids)[:, :3].astype(np.float64)
                             - select(inferred[low], "fluid_prediction", ids)[:, :3])
                a, p = np.square(actual).sum(), np.square(predicted).sum()
                response.append(dict(
                    pair=f"case{high:03}_minus_case{low:03}", nodes=len(ids),
                    relative_l2=ratio(np.square(predicted - actual).sum(), a),
                    amplitude_ratio=ratio(p, a),
                    direction_cosine=float((actual * predicted).sum() / np.sqrt(a * p)) if a and p else None,
                    cfd_rms_m_per_s=float(np.sqrt(a / len(ids))),
                    predicted_rms_m_per_s=float(np.sqrt(p / len(ids))),
                ))
        return flow, response


def select(dataset, key, ids):
    source = dataset["fluid_id"]
    order = np.argsort(source)
    indices = np.searchsorted(source, ids, sorter=order)
    if np.any(indices >= len(source)) or np.any(source[order[indices]] != ids):
        raise ValueError(f"Missing prediction or truth at reference nodes for {key}")
    return dataset[key][order[indices]]


def ratio(numerator, denominator):
    return float(np.sqrt(numerator / denominator)) if denominator else None
