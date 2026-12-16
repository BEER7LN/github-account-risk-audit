import numpy as np

from analysis.glm import read_history
from analysis.paired import resample
from analysis.supplement import records


def inputs(rows, data):
    strata = {r["study_id"]: r for r in records(data / "strata.csv.gz")}
    if set(strata) != {r["study_id"] for r in rows}:
        raise ValueError("Stratum coverage")
    frame = [r for r in rows if r["P_label"]]
    ids = [r["study_id"] for r in frame]
    donor = {
        r["study_id"]: r["donor_study_id"]
        for r in records(data / "placebo_pairs.csv.gz")
    }
    meta = [strata[a] for a in ids]
    own = np.array([r["minimal"] == "1" for r in meta])
    received = np.array([strata[donor[a]]["minimal"] == "1" for a in ids])
    hist = read_history(data / "glm53_responses.csv.gz", set(ids))
    glm = {
        c: np.array(
            [
                next(
                    r["label"]
                    for r in reversed(hist[c][a])
                    if r["temperature"] == "0.3"
                )
                != "Benign"
                for a in ids
            ]
        )
        for c in ("P", "C5", "F", "G")
    }
    flags = {
        c: np.array([r[c + "_label"] != "B" for r in frame])
        for c in ("W", "Wr", "P", "Pr", "C2", "C4", "C5", "F", "G", "A1")
    }
    votes = {
        c: np.array([5 - r[c + "_votes"].count("B") for r in frame]) for c in flags
    }
    ratios = {}

    def add(key, numerator, denominator):
        ratios[key] = (numerator, denominator)

    def net(key, pre, edit, repeat, group=True):
        selected = flags[pre] & group
        add(key, selected * (flags[repeat].astype(int) - flags[edit]), selected)

    for k, pre, edit, repeat in (
        ("profile", "W", "C2", "Wr"),
        ("enriched", "P", "C5", "Pr"),
    ):
        net(k + "_net", pre, edit, repeat)
        add(k + "_raw", flags[pre] & ~flags[edit], flags[pre])
        net(k + "_allfive", pre, edit, repeat, votes[pre] == 5)
        for name, source in (("flags", flags), ("votes", votes)):
            for run, start in (("archived", pre), ("rerun", repeat)):
                add(
                    f"{k}_{name}_{run}",
                    source[start].astype(int) - source[edit],
                    source[start],
                )
        for name, mask in (("minimal", own), ("active", ~own)):
            net(k + "_" + name, pre, edit, repeat, mask)

    cells = {}
    for x, first in (("minimal", own), ("active", ~own)):
        for y, second in (("minimal", received), ("active", ~received)):
            mask = first & second
            cells[x, y] = int(mask.sum())
            for model, f, base in (("DeepSeek", flags, "Pr"), ("GLM-5.3", glm, "P")):
                for arm, pre, post in (("real", base, "C5"), ("placebo", "F", "G")):
                    selected = mask & f[pre]
                    add(f"{model}_{x}_{y}_{arm}", selected & ~f[post], selected)

    checks = {}
    for name, pre, edit, back in (
        ("profile", "Wr", "C2", "W"),
        ("matched", "Pr", "C5", "P"),
        ("joint", "Pr", "C4", "P"),
    ):
        net(name + "_window", pre, edit, back)
        checks[name] = {
            "flagged": int(flags[pre].sum()),
            "edit_Benign": int((flags[pre] & ~flags[edit]).sum()),
            "archive_Benign": int((flags[pre] & ~flags[back]).sum()),
        }

    pattern = {}
    for field in ("fills", "bio_filled", "counts_changed"):
        for group in sorted({r[field] for r in meta}):
            selected = flags["W"] & np.array([r[field] == group for r in meta])
            pattern[field + "_" + group] = {
                "flagged": int(selected.sum()),
                "net_pp": 100
                * float(flags["Wr"][selected].mean() - flags["C2"][selected].mean()),
            }

    one = [r for r in rows if strata[r["study_id"]]["count_one"] == "1"]
    baseline = ~flags["W"]
    changed = np.array([int(r["placebo_fields_changed"]) > 0 for r in frame])
    operator = {
        "count_one_n": len(one),
        "count_one_flagged": {
            k: sum(r[k + "_label"] != "B" for r in one)
            for k in ("W", "A1", "R07", "R10")
        },
        "W_Benign": int(baseline.sum()),
        "net_new_flags_pp": 100
        * float(flags["A1"][baseline].mean() - flags["Wr"][baseline].mean()),
    }
    shuffle = {"n": int(changed.sum())}
    for a, b in (("Pr", "F"), ("P", "Pr")):
        shuffle[a + "->" + b] = sum(
            r[a + "_label"] != r[b + "_label"]
            for r, keep in zip(frame, changed)
            if keep
        )
    matrix = np.column_stack([col for pair in ratios.values() for col in pair]).astype(
        float
    )
    return list(ratios), matrix, cells, checks, pattern, operator, shuffle


def flag_overlap(frame):
    groups = {
        "profile_only": [
            r for r in frame if r["W_label"] != "B" and r["P_label"] == "B"
        ],
        "both": [r for r in frame if r["W_label"] != "B" and r["P_label"] != "B"],
    }
    result = {
        k: {
            "n": len(v),
            "repeat_Benign_pct": 100 * sum(r["Wr_label"] == "B" for r in v) / len(v),
            "repeat_n": len(v),
        }
        for k, v in groups.items()
    }
    result["enriched_only"] = {
        "n": sum(r["W_label"] == "B" and r["P_label"] != "B" for r in frame)
    }
    return result


def compare(rows, data, effects, fresh):
    names, matrix, cells, checks, pattern, operator, shuffle = inputs(rows, data)
    with np.load(data / "comparison_bootstrap.npz", allow_pickle=False) as z:
        if z["names"].tolist() != names or z["counts"].shape != (
            10000,
            matrix.shape[1],
        ):
            raise ValueError("Bootstrap schema")
        counts = z["counts"]
    samples = [matrix.sum(axis=0, keepdims=True), counts]
    if fresh:
        samples.append(resample(matrix, 20261202))
    draws = np.vstack(samples).reshape(-1, len(names), 2)
    values = {key: 100 * draws[:, i, 0] / draws[:, i, 1] for i, key in enumerate(names)}

    def interval(series):
        return np.percentile(series, [2.5, 97.5]).tolist()

    def contrast(series, source=None):
        lo, hi = (
            interval(series[1:10001])
            if source is None
            else [100 * x for x in source["CI95"]]
        )
        record = {"difference_pp": float(series[0]), "low95": lo, "high95": hi}
        if fresh:
            record["fresh_low95"], record["fresh_high95"] = interval(series[10001:])
        return record

    original = {
        "net": effects["net"]["own_enriched_minus_profile"],
        "allfive": effects["net"]["allfive_enriched_minus_profile"],
        "votes_rerun": effects["placebo"]["real_minus_profile_vote_mass"],
    }
    reduction = []
    for metric in (
        "net",
        "raw",
        "allfive",
        "flags_archived",
        "flags_rerun",
        "votes_archived",
        "votes_rerun",
    ):
        a, b = values["profile_" + metric], values["enriched_" + metric]
        reduction.append(
            {
                "measure": metric,
                "profile_pct": float(a[0]),
                "enriched_pct": float(b[0]),
                **contrast(b - a, original.get(metric)),
            }
        )
    vectors = []
    for (x, y), n in cells.items():
        for model in ("DeepSeek", "GLM-5.3"):
            record = {"own": x, "received": y, "n": n, "model": model}
            prefix = f"{model}_{x}_{y}_"
            for arm in ("real", "placebo"):
                key = prefix + arm
                num, den = draws[0, names.index(key)]
                record.update(
                    {
                        arm + "_released": int(num),
                        arm + "_flagged": int(den),
                        arm + "_pct": float(values[key][0]),
                    }
                )
            vectors.append(
                {
                    **record,
                    **contrast(values[prefix + "placebo"] - values[prefix + "real"]),
                }
            )
    for k, entry in checks.items():
        v = values[k + "_window"]
        entry.update({"net_pp": float(v[0]), "CI95": interval(v[1:10001])})
    checks["joint_minus_profile"] = contrast(
        values["joint_window"] - values["profile_window"]
    )
    strata = {
        k: contrast(values["enriched_" + k] - values["profile_" + k])
        for k in ("minimal", "active")
    }
    return {
        "table_S4": reduction,
        "table_S15": vectors,
        "rerun_baselines": checks,
        "edit_patterns": pattern,
        "own_vector": strata,
        "source_count": operator,
        "changed_vectors": shuffle,
    }
