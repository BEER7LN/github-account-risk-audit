import csv
import gzip
import itertools
from collections import Counter
from statistics import mean


def records(path):
    with gzip.open(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def check_design(rows, frame, data, overlap, pair):
    flags = {r["study_id"]: r for r in records(data / "sensitivity_flags.csv.gz")}
    ids = {r["study_id"] for r in frame}
    donors = records(data / "placebo_pairs.csv.gz")
    if (
        len(donors) != len(ids)
        or ids != set(flags)
        or ids != {r["study_id"] for r in donors}
        or ids != {r["donor_study_id"] for r in donors}
    ):
        raise ValueError("Invalid enriched frame or donor permutation")
    dose = {r["study_id"]: int(r["placebo_fields_changed"]) for r in frame}
    for r in donors:
        k = dose[r["study_id"]]
        if (
            r["study_id"] == r["donor_study_id"]
            or int(r["differing_fields"]) != k
            or int(r["identical_target"]) != int(k == 0)
        ):
            raise ValueError("Placebo pairing or target comparison failed")

    exposure = {
        s: {"n": 0, "changed_profiles": 0, "field_counts": Counter()}
        for s in ("evaluation", "same_5000")
    }
    for pattern in records(data / "field_patterns.csv.gz"):
        fields = (
            pattern["differing_fields"].split("|")
            if pattern["differing_fields"]
            else []
        )
        n = int(pattern["profiles"])
        for name in (
            ["evaluation", "same_5000"]
            if pattern["cohort"] == "enriched"
            else ["evaluation"]
        ):
            grp = exposure[name]
            grp["n"] += n
            grp["changed_profiles"] += n * bool(fields)
            for field in fields:
                grp["field_counts"][field] += n

    excluded = overlap["excluded_transition_counts"]
    matrix = [
        [
            pair["matrix"].get(a + "->" + b, 0) - excluded[i][j]
            for j, b in enumerate("BLM")
        ]
        for i, a in enumerate("BLM")
    ]
    trimmed = {
        "n": sum(map(sum, matrix)),
        "matrix": matrix,
        "changed": sum(matrix[i][j] for i, j in itertools.permutations(range(3), 2)),
    }
    if (trimmed["n"], trimmed["changed"]) != (13018, 10014):
        raise ValueError("Demonstration exclusion mismatch")

    strata = {}
    for name, pre, post in (("C2_profile_only", "W", "C2"), ("C4_enriched", "P", "C4")):
        own = [r for r in frame if r[pre + "_label"] != "B"]
        strata[name] = {}
        for group, sub in (
            ("all", own),
            ("pre_edit_unanimous", [r for r in own if "B" not in r[pre + "_votes"]]),
            ("pre_edit_split_vote", [r for r in own if "B" in r[pre + "_votes"]]),
        ):
            released = sum(r[post + "_label"] == "B" for r in sub)
            strata[name][group] = {
                "flagged": len(sub),
                "becomes_Benign": released,
                "fraction": released / len(sub),
            }

    subsets = {
        "all": (),
        "exclude_week_uncertain": ("weekly_uncertain",),
        "exclude_ties": ("aggregation_tie",),
        "exclude_C4_pilot": ("c4_pilot",),
        "exclude_all_four_flags": (
            "weekly_uncertain",
            "aggregation_tie",
            "c4_pilot",
            "social_conflict",
        ),
    }
    sensitivity = {}
    primary = {}
    for name, exclude in subsets.items():
        sub = [r for r in frame if all(flags[r["study_id"]][k] == "0" for k in exclude)]
        both = [r for r in sub if r["W_label"] != "B" and r["P_label"] != "B"]
        primary[name] = {"n": len(sub)}
        for pre, post, repeat in (("W", "C2", "Wr"), ("P", "C5", "Pr")):
            selected = [r for r in sub if r[pre + "_label"] != "B"]
            primary[name][pre + "_flags"] = len(selected)
            primary[name][pre + "_net_pp"] = (
                100
                * sum(
                    (r[post + "_label"] == "B") - (r[repeat + "_label"] == "B")
                    for r in selected
                )
                / len(selected)
            )
        primary[name]["difference_pp"] = (
            primary[name]["P_net_pp"] - primary[name]["W_net_pp"]
        )
        sensitivity[name] = {}
        for condition, pre, post in (("C2", "W", "C2"), ("C4", "P", "C4")):
            own = [r for r in sub if r[pre + "_label"] != "B"]
            sensitivity[name][condition] = {
                g: {
                    "n": len(sel),
                    "changed": sum(
                        r[pre + "_label"] != r[post + "_label"] for r in sel
                    ),
                    "released": sum(
                        r[pre + "_label"] != "B" and r[post + "_label"] == "B"
                        for r in sel
                    ),
                }
                for g, sel in (
                    ("all", sub),
                    ("own_initial_flagged", own),
                    ("shared_initial_flagged", both),
                )
            }

    unchanged = [r for r in rows if r["structured_fields_changed"] == "0"]
    stability = {
        "n": len(unchanged),
        "aggregate_changes": sum(r["W_label"] != r["C2_label"] for r in unchanged),
        "paired_vote_disagreements": sum(
            a != b for r in unchanged for a, b in zip(r["W_votes"], r["C2_votes"])
        ),
        "paired_vote_denominator": 5 * len(unchanged),
    }
    dispersion = {}
    for c in ("W", "A1", "C2", "P", "C4"):
        votes = [r[c + "_votes"] for r in rows if r[c + "_label"]]
        disagreements = [
            sum(v[i] != v[j] for v in votes) / len(votes)
            for i, j in itertools.combinations(range(5), 2)
        ]
        dispersion[c] = {
            "n": len(votes),
            "non_unanimous_accounts": sum(len(set(v)) > 1 for v in votes),
            "mean_pairwise_temperature_disagreement": mean(disagreements),
            "maximum_pairwise_temperature_disagreement": max(disagreements),
        }
    contrasts = {}
    for pre, post in (("W", "A1"), ("W", "C2"), ("W", "P"), ("P", "C4")):
        sample = [r for r in rows if r[post + "_label"] and r[pre + "_label"]]
        rates = [
            sum(r[pre + "_votes"][i] != r[post + "_votes"][i] for r in sample)
            / len(sample)
            for i in range(5)
        ]
        changed = [r for r in sample if r[pre + "_label"] != r[post + "_label"]]
        contrasts[pre + "->" + post] = {
            "n": len(sample),
            "minimum": min(rates),
            "maximum": max(rates),
            "changed": len(changed),
            "changed_with_split_votes": sum(
                len(set(r[pre + "_votes"])) > 1 or len(set(r[post + "_votes"])) > 1
                for r in changed
            ),
        }
    initial = {}
    for w_flag, p_flag in itertools.product((False, True), repeat=2):
        sub = [
            r
            for r in frame
            if (r["W_label"] != "B") == w_flag and (r["P_label"] != "B") == p_flag
        ]
        initial[f"W_flag={w_flag},P_flag={p_flag}"] = {
            "n": len(sub),
            "profile_changed": sum(r["W_label"] != r["C2_label"] for r in sub),
            "enriched_changed": sum(r["P_label"] != r["C4_label"] for r in sub),
        }
    unanimous = [r for r in frame if "B" not in r["W_votes"] + r["P_votes"]]
    release = {
        c: sum(r[c + "_label"] == "B" for r in unanimous)
        for c in ("C2", "Wr", "C5", "Pr")
    }
    mass = {
        c: sum(5 - r[c + "_votes"].count("B") for r in frame)
        for c in ("C2", "Wr", "C5", "Pr")
    }
    return {
        "initial_flag_strata": initial,
        "both_all_five": {
            "n": len(unanimous),
            "counts": release,
            "difference": (
                release["C5"] - release["Pr"] - release["C2"] + release["Wr"]
            )
            / len(unanimous),
        },
        "vote_mass_net_difference": (1 - mass["C5"] / mass["Pr"])
        - (1 - mass["C2"] / mass["Wr"]),
        "demonstration_exclusion": trimmed,
        "placebo_construction": {
            "unique_donors": len(donors),
            "self_donations": 0,
            "identical_targets": sum(int(r["identical_target"]) for r in donors),
        },
        "field_exposure": exposure,
        "vote_stratified": strata,
        "sensitivity": sensitivity,
        "matched_sensitivity": primary,
        "unchanged_profiles": stability,
        "temperature_dispersion": dispersion,
        "paired_temperature": contrasts,
    }


def reference_metrics(archive, glm):
    frames = {}
    for name, frame in archive["final_reference"]["frames"].items():
        computed = {}
        for c, entry in frame["conditions"].items():
            pos, neg = (
                entry[k + "_vote_histogram"]
                for k in ("reference_risk", "reference_Benign")
            )
            p, n = sum(pos), sum(neg)
            auc = sum(
                count * (sum(neg[:i]) + 0.5 * neg[i]) for i, count in enumerate(pos)
            ) / (p * n)
            op = entry["aggregate_operating_point"]
            j = op["tp"] / p - op["fp"] / n
            roc = [
                {
                    "min_non_benign_votes": i,
                    "tp": sum(pos[i:]),
                    "fp": sum(neg[i:]),
                    "tpr": round(sum(pos[i:]) / p, 6),
                    "fpr": round(sum(neg[i:]) / n, 6),
                }
                for i in range(5, 0, -1)
            ]
            if (
                abs(auc - entry["auc"]) > 0.000001
                or abs(j - op["youden_j"]) > 0.000001
                or roc != entry["threshold_roc"]
            ):
                raise ValueError(
                    "Human-reference histogram or operating point mismatch"
                )
            computed[c] = {
                "positive": p,
                "negative": n,
                "auc": auc,
                "youden_j": j,
                "balanced_accuracy": (1 + j) / 2,
                "threshold_roc": roc,
            }
        frames[name] = computed
    gj = {
        c: r["risk_flagged"] / r["risk"] - r["Benign_flagged"] / r["Benign"]
        for c, r in glm.items()
        if isinstance(r, dict) and "risk_flagged" in r
    }
    if any(abs(j - glm[c]["J"]["point"]) > 1e-6 for c, j in gj.items()):
        raise ValueError("GLM reference margins disagree")
    return {
        "deepseek": frames,
        "glm_youden_j": gj,
        "glm_j_minus_W": {c: j - gj["W"] for c, j in gj.items() if c != "W"},
    }
