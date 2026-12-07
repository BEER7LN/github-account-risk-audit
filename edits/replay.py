from collections import Counter
import math
from .common import cases, jsonl, require
from . import edit_policy as policy
from .feature_formulas import (
    summarize_public_activity_events,
    compute_activity_diversity,
    compute_state_graph_metrics,
    compute_follow_social_metrics,
)


def check_replay(root):
    inputs = {
        c: {r["account_id"]: r for r in jsonl(root / f"02_edits/inputs/{c}.jsonl.gz")}
        for c in ("P", "C4")
    }
    ledger = {r["account_id"]: r for r in jsonl(root / "02_edits/ledgers/C4.jsonl.gz")}
    flags = {r["account_id"]: r for r in cases(root)}
    checks = Counter()
    uncertain = set()
    seen = set()

    def check(name, value):
        checks[name] += 1
        require(value, f"Formula/edit replay failed: {name} ({key})")

    def same(a, b):
        if a is None or b is None:
            return a is b
        return math.isclose(a, b, abs_tol=1e-12, rel_tol=1e-12)

    for row in jsonl(root / "02_edits/source_records.jsonl.gz"):
        key = row["account_id"]
        require(key not in seen, "Duplicate replay identity")
        seen.add(key)
        old, new = (inputs["P"][key]["top15"], inputs["C4"][key]["top15"])
        pf = inputs["C4"][key]["numeric_fields"]
        ci = {
            r["source_type"]: r["payload"]
            for r in row["activity_record"]["snapshot_capture"]["captured_inputs"]
        }
        ev, search = (
            ci["github_public_events_api"],
            ci["github_issue_pr_search_counts"],
        )
        metrics = summarize_public_activity_events(ev["events"])
        original = {k: metrics[k] for k in ("activity_90d_total", "burstiness_1h_max")}
        original["activity_diversity"] = compute_activity_diversity(
            metrics["activity_diversity_event_categories"],
            issue_90d_count=search["issue_90d_count"],
            pr_90d_count=search["pr_90d_count"],
        )
        original["pr_90d_count"] = search["pr_90d_count"]
        original["pr_merged_rate"] = search["pr_merged_count"] / max(
            search["pr_90d_count"], 1
        )
        original["commit_90d_count"] = ci["github_contribution_totals"]["commit_count"]
        original["commit_merged_rate"] = min(
            original["commit_90d_count"]
            / max(
                ci["github_commit_search_count"]["public_authored_commit_90d_count"], 1
            ),
            1,
        )
        history = row["states_record"]["snapshot_capture"]["captured_inputs"][0][
            "payload"
        ]["history"]
        original.update(compute_state_graph_metrics(history))
        graph = row["follow_record"]["snapshot_capture"]["account_snapshot"][
            "social_graph"
        ]
        original.update(
            compute_follow_social_metrics(
                set(graph["followers"]["sample_logins"]),
                set(graph["following"]["sample_logins"]),
            )
        )
        for field in old:
            if field not in ("followers_count", "following_count", "public_repos"):
                check("original_" + field, same(original[field], old[field]))
        social, action = policy.sync_social_after_c2(
            old,
            {
                "following_count": {
                    "before": row["c2_following_before"],
                    "after": row["c2_following_after"],
                    "action": row["c2_following_action"],
                }
            },
            pf["followers_count"],
            row["follow_record"],
        )
        for field in ("social_graph_mutual", "social_graph_score"):
            check("edited_" + field, same(social[field], new[field]))
        result, actions, applied = policy.simulate_pack(
            social,
            row["states_record"],
            row["activity_record"],
            pf["public_repositories_count"],
        )
        check("simulation_applied", applied)
        for field in old:
            if field not in (
                "social_graph_mutual",
                "social_graph_score",
                "followers_count",
                "following_count",
                "public_repos",
            ):
                check("edited_" + field, same(result[field], new[field]))
        is_uncertain = any(
            (
                "weekly_contribution_counts_unavailable_may_cross_tier"
                in a.get("note", "")
                for a in actions
            )
        )
        check(
            "uncertainty_flag",
            is_uncertain
            == row["weekly_uncertain"]
            == bool(int(flags[key]["weekly_uncertain"])),
        )
        if is_uncertain:
            uncertain.add(key)
        breakdown = Counter()
        for a in actions:
            if a.get("units", 0):
                if "billing_split" in a:
                    breakdown.update(a["billing_split"])
                else:
                    breakdown[a.get("billed_under") or "contribution_action"] += a[
                        "units"
                    ]
        k = action["removed_edges_total"] if action else None
        if action:
            check(
                "following_count",
                pf["following_count"] == row["c2_following_before"] - k,
            )
        units, joint = policy.merge_joint_cost(
            {"units_breakdown": row["c2_units_breakdown"]}, breakdown, k
        )
        check(
            "pca_unit_sum", sum(breakdown.values()) == ledger[key]["pca12_units_total"]
        )
        check("joint_units", units == ledger[key]["joint_units_total"])
        check("joint_breakdown", joint == ledger[key]["joint_units_breakdown"])
        check(
            "pack_cost",
            ledger[key]["pca12_units_total"] == (5 if row["c4_pack"] == "main" else 6),
        )
    require(
        seen == set(inputs["P"]) == set(inputs["C4"]) == set(ledger),
        "Replay population mismatch",
    )
    require(len(uncertain) == 828, "Weekly uncertainty denominator drift")
    return {
        "accounts": len(seen),
        "checks": dict(checks),
        "weekly_uncertain": len(uncertain),
        "failures": 0,
        "scope": "Stored-source formula replay and offline simulated operations; no GitHub actions.",
    }


if __name__ == "__main__":
    from argparse import ArgumentParser
    from pathlib import Path
    import json

    parser = ArgumentParser()
    parser.add_argument("--package", type=Path, required=True)
    print(json.dumps(check_replay(parser.parse_args().package), indent=2))
