import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from analysis.comparisons import compare, flag_overlap
from analysis.tables import additional_tables
from analysis.paired import summarize
from analysis.glm import summarize_glm
from analysis.margins import paired_tests
from analysis.supplement import check_design, reference_metrics
from analysis.tables import save_tables, table5
from analysis.supervised import aggregate_scores
from protocols.scoring import majority_label

ROOT = Path(__file__).resolve().parent
RUNS = (
    "W A1 C2 P C4 C5 F G Wr Pr R02 R05 R06 R07 R08 R10 R11 swapped demo_count".split()
)
CORE = RUNS[:10]
ENRICHED = set("P C4 C5 F G Wr Pr".split())
FIRST = {"B", "T"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads((ROOT / path).read_bytes())


def load_data():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    with gzip.open(ROOT / "data/model_outputs.csv.gz", "rt", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(
        len(rows) == len({r["study_id"] for r in rows}) == 13020, "Evaluation frame"
    )
    for r in rows:
        for run in RUNS:
            slots, label = r[run + "_votes"], r[run + "_label"]
            present = bool(slots)
            if run in ENRICHED:
                require(present == bool(r["placebo_fields_changed"]), run + " cohort")
            elif run != "demo_count":
                require(present, run + " coverage")
            if not present:
                require(not label, "Outcome without votes")
                continue
            allowed = set("TLU-") if run == "R02" else set("BLM-")
            require(len(slots) == 5 and set(slots) <= allowed, run + " vote alphabet")
            require(run not in CORE or "-" not in slots, "Incomplete core observation")
            require(
                majority_label(list(slots.replace("-", ""))) == label,
                run + " recorded label",
            )
    return rows


def transitions(rows, pre, post):
    pairs = Counter(
        (r[pre + "_label"], r[post + "_label"])
        for r in rows
        if r[pre + "_label"] and r[post + "_label"]
    )
    n = sum(pairs.values())
    changed = sum(count for (a, b), count in pairs.items() if a != b)
    released = sum(
        count for (a, b), count in pairs.items() if a not in FIRST and b in FIRST
    )
    new_flags = sum(
        count for (a, b), count in pairs.items() if a in FIRST and b not in FIRST
    )
    flagged = sum(count for (a, _), count in pairs.items() if a not in FIRST)
    rank = {"B": 0, "L": 1, "M": 2, "T": 0, "U": 2}
    lower = sum(count for (a, b), count in pairs.items() if rank[b] < rank[a])
    direction = (
        {
            "toward_Benign": lower,
            "toward_Malicious": changed - lower,
            "initial_Benign": n - flagged,
        }
        if pre != "R02"
        else {"initial_trusted": n - flagged}
    )
    return {
        **direction,
        "new_flags_pct": 100 * new_flags / (n - flagged),
        "n": n,
        "changed": changed,
        "changed_pct": 100 * changed / n,
        "flagged_before": flagged,
        "released": released,
        "new_flags": new_flags,
        "binary_changes": released + new_flags,
        "released_pct": 100 * released / flagged,
        "matrix": {a + "->" + b: v for (a, b), v in sorted(pairs.items())},
    }


def distribution(rows, run):
    counts = Counter(r[run + "_label"] for r in rows if r[run + "_label"])
    return {
        "n": sum(counts.values()),
        "classes": dict(sorted(counts.items())),
        "flagged": sum(v for k, v in counts.items() if k not in FIRST),
    }


def pca():
    results = {}
    for name, expected in read_json("reported/pca.json").items():
        d = read_json("data/pca_" + name + ".json")
        values, vectors = np.linalg.eigh(d["correlation"])
        order = np.argsort(-values)
        ratios = values[order][:5] / values.sum()
        weights = (vectors[:, order[:5]] ** 2) @ ratios
        ranked = [d["fields"][i] for i in np.argsort(-weights)[:15]]
        require(
            ranked == expected["top15"]
            and np.allclose(ratios, expected["variance_ratios"]),
            "PCA " + name,
        )
        results[name] = {
            "n": d["n"],
            "top15": ranked,
            "variance_retained": float(ratios.sum()),
        }
    return results


def compute(fresh):
    rows = load_data()
    frame = [r for r in rows if r["P_label"]]
    require(len(frame) == 5000, "Enriched frame")
    comparisons = [
        ("W", "A1", 6845),
        ("W", "C2", 2324),
        ("W", "P", 805),
        ("P", "C4", 318),
        ("P", "C5", 282),
        ("W", "Wr", 219),
        ("P", "Pr", 84),
        ("Pr", "F", 161),
        ("F", "G", 273),
    ]
    paired = {}
    for a, b, expected in comparisons:
        result = transitions(rows, a, b)
        require(result["changed"] == expected, a + " to " + b)
        paired[a + "->" + b] = result
    model = {run: distribution(rows, run) for run in RUNS}
    lookup = {"v10.1": "swapped"}
    published = read_json("reported/model_comparison.json")
    for name, values in published["distributions"].items():
        obs = model[lookup.get(name, name)]
        require((obs["n"], obs["flagged"]) == (values["n"], values["flagged"]), name)
    pilots = [
        r
        for r in rows
        if r["demo_count_label"]
        and "-" not in r["swapped_votes"] + r["demo_count_votes"]
    ]
    operator = {
        a + "->" + b: transitions(rows, a, b)
        for a, b in [("R07", "R10"), ("R10", "R11"), ("R02", "R05"), ("W", "swapped")]
    }
    operator["swapped->demo_count_complete"] = transitions(
        pilots, "swapped", "demo_count"
    )
    require(
        len(pilots)
        == published["count_in_demonstrations_only_DeepSeek_pilots"][
            "accounts_with_five_valid_votes_in_both"
        ],
        "Pilot intersection",
    )
    estimates = summarize(frame, ROOT / "data", fresh)
    archive = read_json("reported/paired_edits.json")
    for key, values in archive["net_effects"].items():
        if key in estimates["net"]:
            cur = estimates["net"][key]
            require(
                np.isclose(cur["estimate"], values["net"])
                and np.allclose(cur["CI95"], values["net_CI95"]),
                key,
            )
    for key, values in archive["differences"].items():
        require(np.allclose(estimates["net"][key]["CI95"], values["CI95"]), key)
    placebo = read_json("reported/placebo.json")
    for key, old in [
        ("placebo_raw", "placebo_raw"),
        ("profile_raw", "profile_Wr_raw"),
        ("real_raw", "real_Pr_raw"),
        ("placebo_vote_mass", "placebo_vote_mass"),
        ("real_vote_mass", "real_vote_mass"),
        ("profile_vote_mass", "profile_vote_mass"),
    ]:
        require(
            np.allclose(
                estimates["placebo"][key]["CI95"], placebo["intervals"][old], atol=1e-6
            ),
            key,
        )
    units = {
        k: np.percentile([int(r[k]) for r in frame], [25, 50, 75]).tolist()
        for k in ("profile_units", "bundle_units")
    }
    second = summarize_glm(frame, ROOT / "data", fresh)
    design = check_design(
        rows,
        frame,
        ROOT / "data",
        read_json("data/demonstration_overlap.json"),
        operator["R07->R10"],
    )
    appendix = read_json("reported/appendix.json")
    require(
        design["field_exposure"] == appendix["profile_field_exposure"], "Field exposure"
    )
    require(
        np.isclose(
            design["both_all_five"]["difference"],
            archive["composition"]["same_accounts_allfive_both"]["difference"],
        )
        and np.isclose(
            design["vote_mass_net_difference"],
            archive["composition"]["vote_mass_all_5000"]["difference"],
        ),
        "Composition",
    )
    for subset, arms in design["sensitivity"].items():
        archived = appendix["sensitivity"][subset]["denominators"]
        for arm, groups in arms.items():
            for group, cell in groups.items():
                expected = archived[arm][group]
                require(
                    (cell["n"], cell["changed"], cell["released"])
                    == (
                        expected["any_change"]["denominator"],
                        expected["any_change"]["count"],
                        expected["becomes_Benign"]["count"],
                    ),
                    subset,
                )
    require(
        second["W_labelled"] == 4999
        and second["repeat_subsets"]["W_and_P_repeat_overlap"] == 1401,
        "GLM response and repeat coverage",
    )
    require(
        np.allclose(
            [
                second["own_flagged"][c]["net"]["point"]
                for c in ("profile", "enriched", "full_bundle_C4")
            ],
            [0.3405, 0.1939, 0.5138],
            atol=0.00005,
        ),
        "GLM net release",
    )
    reference = reference_metrics(
        read_json("reported/reference_summary.json"),
        read_json("reported/glm53_reference.json"),
    )
    extra = compare(rows, ROOT / "data", estimates, fresh)
    require(
        [r["n"] for r in extra["table_S15"][::2]] == [608, 1132, 1132, 2128],
        "Vector strata",
    )
    require(
        np.allclose(
            [v["difference_pp"] for v in extra["table_S4"]],
            [-10.31, -9.68, -13.19, -4.77, -6.51, -4.04, -7.93],
            atol=0.005,
        ),
        "Table S4",
    )
    require(
        [extra["rerun_baselines"][k]["edit_Benign"] for k in ("matched", "joint")]
        == [216, 262],
        "Matched and joint edits on rerun flags",
    )
    require(
        (operator["R07->R10"]["new_flags"], operator["R07->R10"]["initial_Benign"])
        == (3766, 4331),
        "GLM source count",
    )
    for k in ("3", "4", "5", "both5"):
        c = archive["composition"]
        base = c["same_accounts_allfive_both"] if k == "both5" else c["depth_strata"][k]
        actual = estimates["composition"]["difference_" + k]
        require(
            np.allclose(actual["CI95"], base["difference_CI95"])
            and np.isclose(actual["estimate"], base["difference"]),
            "Vote depth " + k,
        )
    overlap = {"DeepSeek": flag_overlap(frame), "GLM-5.3": second.pop("flag_overlap")}
    require(
        [
            overlap[m][k]["n"]
            for m in ("DeepSeek", "GLM-5.3")
            for k in ("profile_only", "both", "enriched_only")
        ]
        == [772, 420, 15, 311, 2599, 533],
        "Flag overlap",
    )
    return {
        **extra,
        **additional_tables(
            frame,
            estimates,
            design,
            model,
            reference,
            read_json("reported/reference_checks.json"),
            read_json("reported/reference_summary.json"),
            read_json("data/demonstration_overlap.json"),
            units,
            read_json("reported/placebo_reference.json"),
        ),
        "flag_overlap": overlap,
        "evaluation_accounts": len(rows),
        "enriched_accounts": len(frame),
        "glm53": second,
        "table_5": table5(frame, estimates, second),
        "design_checks": design,
        "reference_metrics": reference,
        "paired_tests": paired_tests(paired),
        "supervised": aggregate_scores(
            ROOT / "data", read_json("reported/supervised_summary.json")
        ),
        "model_distributions": model,
        "protocol_transitions": paired,
        "operator_comparisons": operator,
        "paired_effects": estimates,
        "nominal_units_quartiles": units,
        "structured_profiles_changed": sum(
            int(r["structured_fields_changed"]) for r in rows
        ),
        "pca": pca(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Recompute the public account-risk audit measurements."
    )
    parser.add_argument(
        "--resample",
        action="store_true",
        help="Also draw fresh paired bootstrap samples.",
    )
    parser.add_argument(
        "--output", type=Path, help="Save the full machine-readable results as JSON."
    )
    parser.add_argument(
        "--tables", type=Path, help="Write the numerical tables as CSV files."
    )
    parser.add_argument(
        "--figures",
        type=Path,
        help="Render the seven paper figures as PDFs (requires matplotlib).",
    )
    args = parser.parse_args()
    result = compute(args.resample)
    if args.tables:
        save_tables(args.tables, result)
    if args.figures:
        from analysis.figures import render

        render(
            args.figures,
            result,
            read_json("reported/reference_summary.json")["final_reference"],
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(
        f"Evaluation accounts: {result['evaluation_accounts']:,}; enriched frame: {result['enriched_accounts']:,}"
    )
    for group, key in [
        ("net", "profile_own"),
        ("net", "enriched_own"),
        ("net", "shared_enriched_minus_profile"),
        ("placebo", "placebo_raw"),
    ]:
        value = result["paired_effects"][group][key]
        lo, hi = np.array(value["CI95"]) * 100
        print(f"{key:30} {100 * value['estimate']:6.2f}   95% CI [{lo:.2f}, {hi:.2f}]")
    print(
        "Verified file hashes, recorded pluralities, published comparisons and PCA rankings."
    )
    contrast = result["glm53"]["differences"]["net_enriched_minus_profile"]
    print(
        f"GLM-5.3 matched minus profile: {100 * contrast['point']:.2f} pp, 95% CI [{100 * contrast['CI95'][0]:.2f}, {100 * contrast['CI95'][1]:.2f}]"
    )
