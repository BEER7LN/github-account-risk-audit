from collections import defaultdict
from statistics import mean

from analysis.supplement import records


def aggregate_scores(data, archive):
    groups = defaultdict(list)
    for r in records(data / "supervised_repeats.csv.gz"):
        tp, tn, fp, fn, credit = (
            int(r[k]) for k in ("tp", "tn", "fp", "fn", "twice_auc_pair_credit")
        )
        positive, negative = tp + fn, tn + fp
        auc = credit / (2 * positive * negative)
        ba = (tp / positive + tn / negative) / 2
        key = "|".join(
            r[k] for k in ("classifier", "features", "training_set", "evaluation_set")
        )
        groups[key].append((auc, ba))
    scores = {
        k: {
            "fold_repeats": len(v),
            "mean_AUC": mean(a for a, _ in v),
            "mean_BA": mean(b for _, b in v),
        }
        for k, v in groups.items()
    }
    for name, frame in (("AUC_V", "V"), ("AUC_VP_LR", "VP")):
        for k, reference in archive[name].items():
            if abs(scores[k + "|base_only|" + frame]["mean_AUC"] - reference) > 1e-6:
                raise ValueError("Supervised AUC " + k)
    obs = scores["LR|added12|base_only|V"]["mean_BA"]
    null = records(data / "supervised_permutations.csv.gz")
    extreme = sum(float(r["mean_BA"]) >= obs for r in null)
    p = (1 + extreme) / (1 + len(null))
    if (
        extreme != archive["permutation"]["at_least_observed"]
        or abs(p - archive["permutation"]["p_one_sided"]) > 1e-6
    ):
        raise ValueError("Permutation tail mismatch")
    return {
        "repeat_averages": scores,
        "permutation": {"n": len(null), "at_least_observed": extreme, "p_one_sided": p},
    }
