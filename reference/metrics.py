import math
import statistics

LABELS = ("Benign", "Likely Malicious", "Malicious")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rate(k, n):
    return {"count": k, "denominator": n, "fraction": k / n if n else None}


def paired_agreement(group, a, b):
    eligible = [r for r in group if r[a] and r[b]]
    sub = [r for r in eligible if r["human_label"] in LABELS]
    before = sum((r[a] == r["human_label"] for r in sub))
    after = sum((r[b] == r["human_label"] for r in sub))
    gain = sum((r[a] != r["human_label"] and r[b] == r["human_label"] for r in sub))
    loss = sum((r[a] == r["human_label"] and r[b] != r["human_label"] for r in sub))
    require(after - before == gain - loss, "Paired agreement accounting")
    return {
        "eligible": len(eligible),
        "unknown": len(eligible) - len(sub),
        "n": len(sub),
        "before": before,
        "after": after,
        "gain": gain,
        "loss": loss,
        "both_agree": before - loss,
        "both_differ": len(sub) - before - gain,
        "net": gain - loss,
        "difference_percentage_points": 100 * (gain - loss) / len(sub),
    }


def weighted_base(group, a, b, populations):
    groups = {
        p: [r for r in group if r["pool"] == p and r["core_sample"] == "True"]
        for p in populations
    }
    require(
        all((len(g) == 150 for g in groups.values())),
        "Original stratified base allocation",
    )
    total = sum(populations.values())
    result = {}
    for metric in ("before", "after", "difference"):
        scores = {}
        for p, sub in groups.items():
            scores[p] = []
            for r in sub:
                d = int(r["human_label"] in LABELS)
                x, y = (
                    int(d and r[a] == r["human_label"]),
                    int(d and r[b] == r["human_label"]),
                )
                scores[p].append(
                    (d, {"before": x, "after": y, "difference": y - x}[metric])
                )
        den = sum(
            (
                populations[p] / total * statistics.mean((d for d, y in g))
                for p, g in scores.items()
            )
        )
        num = sum(
            (
                populations[p] / total * statistics.mean((y for d, y in g))
                for p, g in scores.items()
            )
        )
        estimate = num / den
        var = (
            sum(
                (
                    (populations[p] / total) ** 2
                    * (1 - len(g) / populations[p])
                    * statistics.variance((y - estimate * d for d, y in g))
                    / len(g)
                    for p, g in scores.items()
                )
            )
            / den**2
        )
        se = math.sqrt(var)
        result[metric] = {
            "estimate": estimate,
            "standard_error": se,
            "normal_95_interval": [
                estimate - 1.959963984540054 * se,
                estimate + 1.959963984540054 * se,
            ],
            "estimated_determinate_fraction": den,
        }
    return result


def reference_metrics(group, condition):
    group = [r for r in group if r["human_label"] in LABELS and r[condition]]
    matrix = [
        [
            sum((r["human_label"] == a and r[condition] == b for r in group))
            for b in LABELS
        ]
        for a in LABELS
    ]
    n = len(group)
    hm, mm = (
        [sum(row) for row in matrix],
        [sum((matrix[i][j] for i in range(3))) for j in range(3)],
    )
    agree = sum((matrix[i][i] for i in range(3)))
    chance = sum((a * b for a, b in zip(hm, mm))) / n**2
    tp = sum((matrix[i][j] for i in (1, 2) for j in (1, 2)))
    fp, fn, tn = (sum(matrix[0][1:]), sum((matrix[i][0] for i in (1, 2))), matrix[0][0])
    return {
        "n": n,
        "matrix_reference_rows_model_columns": matrix,
        "agreement": rate(agree, n),
        "kappa": (agree / n - chance) / (1 - chance) if chance < 1 else None,
        "macro_F1": sum(
            (
                2 * matrix[i][i] / (hm[i] + mm[i]) if hm[i] + mm[i] else 0
                for i in range(3)
            )
        )
        / 3,
        "per_class": {
            label: {
                "reference_n": hm[i],
                "predicted_n": mm[i],
                "correct": matrix[i][i],
                "recall": matrix[i][i] / hm[i] if hm[i] else None,
                "precision": matrix[i][i] / mm[i] if mm[i] else None,
            }
            for i, label in enumerate(LABELS)
        },
        "binary": {
            "reference_risk_flagged": rate(tp, tp + fn),
            "reference_Benign_flagged": rate(fp, fp + tn),
            "flagged_reference_risk_share": rate(tp, tp + fp),
            "balanced_accuracy_against_reference": (tp / (tp + fn) + tn / (tn + fp))
            / 2,
        },
        "constant_all_Benign": {
            "agreement": rate(hm[0], n),
            "kappa": 0.0,
            "macro_F1": 2 * hm[0] / (n + hm[0]) / 3,
            "binary_balanced_accuracy_against_reference": 0.5,
        },
    }


def reference_movements(group, a, b):
    group = [r for r in group if r["human_label"] in LABELS and r[a] and r[b]]
    result = {}
    for key, benign in [("reference_risk", False), ("reference_Benign", True)]:
        sub = [r for r in group if (r["human_label"] == "Benign") == benign]
        flagged = [r for r in sub if r[a] != "Benign"]
        result[key] = {
            "population": len(sub),
            "flagged_before": len(flagged),
            "flagged_after": sum((r[b] != "Benign" for r in sub)),
            "initial_flags_to_Benign": rate(
                sum((r[b] == "Benign" for r in flagged)), len(flagged)
            ),
            "new_flags": sum((r[a] == "Benign" and r[b] != "Benign" for r in sub)),
        }
    return result


import math

POOL_N = {"enriched": 5000, "outside": 8000}
POOL_SELECTED = {"enriched": 150, "outside": 150}
Z = 1.959963984540054


def wilson(k: int, n: int) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + Z * Z / n
    centre = (p + Z * Z / (2 * n)) / d
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return [round(100 * (centre - half), 2), round(100 * (centre + half), 2)]


def pool(r: dict[str, str]) -> str:
    return "enriched" if r["P"] else "outside"


def weighted_ratio(rows, y, x) -> dict:
    strata = {}
    for r in rows:
        strata.setdefault(pool(r), []).append(r)
    num = den = 0.0
    for h, rs in strata.items():
        w = POOL_N[h] / POOL_SELECTED[h]
        num += w * sum((y(r) for r in rs))
        den += w * sum((x(r) for r in rs))
    if den == 0:
        return {"estimate": None}
    ratio = num / den
    var = 0.0
    for h, rs in strata.items():
        n_h = len(rs)
        w = POOL_N[h] / POOL_SELECTED[h]
        z = [w * (y(r) - ratio * x(r)) / den for r in rs]
        if n_h > 1:
            mean = sum(z) / n_h
            s2 = sum(((v - mean) ** 2 for v in z)) / (n_h - 1)
            var += n_h * n_h * (1 - POOL_SELECTED[h] / POOL_N[h]) * s2 / n_h
    se = math.sqrt(var)
    unweighted_num = sum((y(r) for r in rows))
    unweighted_den = sum((x(r) for r in rows))
    return {
        "estimate": ratio,
        "standard_error": se,
        "normal95": [ratio - Z * se, ratio + Z * se],
        "unweighted": [unweighted_num, unweighted_den],
        "strata_n": {h: len(rs) for h, rs in strata.items()},
    }
