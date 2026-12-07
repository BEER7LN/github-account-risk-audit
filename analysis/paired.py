import csv
import gzip
from pathlib import Path

import numpy as np


def indicators(rows, analysis):
    runs = ("W", "C2", "P", "C4", "C5", "Wr", "Pr", "F", "G")
    flags = {k: np.array([r[k + "_label"] != "B" for r in rows]) for k in runs}
    votes = {k: np.array([5 - r[k + "_votes"].count("B") for r in rows]) for k in runs}
    columns = {}
    measures = {}

    def ratio(name, numerator, denominator):
        columns[name + ".num"] = numerator
        columns[name + ".den"] = denominator
        measures[name] = ("ratio", name + ".num", name + ".den")

    def difference(name, a, b):
        measures[name] = ("difference", a, b)

    if analysis == "net":
        shared = flags["W"] & flags["P"]
        for prefix, base, edit, rerun in (
            ("profile", "W", "C2", "Wr"),
            ("enriched", "P", "C5", "Pr"),
        ):
            groups = {
                "own": flags[base],
                "allfive": flags[base] & (votes[base] == 5),
                "benignvote": flags[base] & (votes[base] < 5),
                "shared": shared,
            }
            for group, mask in groups.items():
                name = prefix + "_" + group
                ratio(name + "_edit", mask & ~flags[edit], mask)
                ratio(name + "_rerun", mask & ~flags[rerun], mask)
                difference(name, name + "_edit", name + "_rerun")
        mask = flags["P"]
        ratio("fullbundle_edit", mask & ~flags["C4"], mask)
        difference("enriched_fullbundle_own", "fullbundle_edit", "enriched_own_rerun")
        for group in ("own", "shared", "allfive"):
            difference(
                group + "_enriched_minus_profile",
                "enriched_" + group,
                "profile_" + group,
            )
    elif analysis == "composition":
        for group in ("3", "4", "5", "both5"):
            for prefix, pre, edit, rerun in (
                ("profile", "W", "C2", "Wr"),
                ("enriched", "P", "C5", "Pr"),
            ):
                if group == "both5":
                    mask = (votes["W"] == 5) & (votes["P"] == 5)
                else:
                    mask = flags[pre] & (votes[pre] == int(group))
                ratio(
                    prefix + "_" + group,
                    mask * (flags[rerun].astype(int) - flags[edit]),
                    mask,
                )
            difference("difference_" + group, "enriched_" + group, "profile_" + group)
    elif analysis == "placebo":
        for name, pre, post in [
            ("placebo", "F", "G"),
            ("real", "Pr", "C5"),
            ("profile", "Wr", "C2"),
        ]:
            ratio(name + "_raw", flags[pre] & ~flags[post], flags[pre])
            ratio(name + "_vote_mass", votes[pre] - votes[post], votes[pre])
        for metric in ("raw", "vote_mass"):
            for new, old in [
                ("placebo", "real"),
                ("placebo", "profile"),
                ("real", "profile"),
            ]:
                difference(
                    new + "_minus_" + old + "_" + metric,
                    new + "_" + metric,
                    old + "_" + metric,
                )
        dose = np.array([int(r["placebo_fields_changed"]) for r in rows])
        for low, high in [(0, 0), (1, 4), (5, 8), (9, 12)]:
            group = (dose >= low) & (dose <= high)
            for name, pre, post in [("placebo", "F", "G"), ("real", "Pr", "C5")]:
                mask = group & flags[pre]
                ratio(f"{name}_dose_{low}_{high}", mask & ~flags[post], mask)
            difference(
                f"dose_difference_{low}_{high}",
                f"placebo_dose_{low}_{high}",
                f"real_dose_{low}_{high}",
            )
    else:
        raise ValueError(analysis)
    return (
        list(columns),
        np.column_stack(list(columns.values())).astype(float),
        measures,
    )


def resample(matrix, seed, replicates=10000):
    rng = np.random.default_rng(seed)
    n = len(matrix)
    p = np.full(n, 1 / n)
    blocks = []
    for start in range(0, replicates, 125):
        weights = rng.multinomial(n, p, size=min(125, replicates - start))
        blocks.append(weights.astype(float) @ matrix)
    return np.vstack(blocks)


def estimates(columns, counts, measures):
    values = dict(zip(columns, counts.T))
    result = {}
    for name, (operation, a, b) in measures.items():
        value = values[a] / values[b] if operation == "ratio" else values[a] - values[b]
        result[name] = values[name] = value
    return result


def summarize(rows, data_dir, fresh):
    output = {}
    for name, seed in [
        ("net", 20261125),
        ("placebo", 20261126),
        ("composition", 20261126),
    ]:
        columns, matrix, measures = indicators(rows, name)
        points = estimates(columns, matrix.sum(axis=0), measures)
        with gzip.open(Path(data_dir) / f"{name}_bootstrap.csv.gz", "rt") as f:
            if next(csv.reader([f.readline()])) != columns:
                raise ValueError("Resample columns do not match " + name)
            counts = np.loadtxt(f, delimiter=",", dtype=int)
        if counts.shape != (10000, len(columns)):
            raise ValueError("Incorrect resample dimensions")
        historical = estimates(columns, counts, measures)
        new = estimates(columns, resample(matrix, seed), measures) if fresh else {}
        output[name] = {}
        for key, point in points.items():
            entry = {
                "estimate": float(point),
                "CI95": np.percentile(historical[key], [2.5, 97.5]).tolist(),
            }
            if key in new:
                entry["new_CI95"] = np.percentile(new[key], [2.5, 97.5]).tolist()
            output[name][key] = entry
    return output
