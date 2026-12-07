from __future__ import annotations
from collections import Counter
from datetime import datetime, timedelta
from typing import Any
from .feature_formulas import (
    compute_activity_diversity,
    compute_follow_social_metrics,
    compute_state_graph_metrics,
    summarize_public_activity_events,
)

MAIN_SETUP_UNITS = 1
DEGRADED_ISSUE_ADD = 2


def parse_ts(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def state_from_count(total: int) -> str:
    if total >= 20:
        return "Core"
    if total >= 5:
        return "Contributor"
    if total >= 1:
        return "Observer"
    return "Silent"


def pick_active_week(history: list[dict[str, Any]]) -> int | None:
    states = [e["state"] for e in history]
    for idx in range(len(states) - 2, 0, -1):
        if (
            states[idx] == "Silent"
            and states[idx - 1] == "Silent"
            and (states[idx + 1] == "Silent")
        ):
            return idx
    return None


def week_containing(history: list[dict[str, Any]], moment: datetime) -> int | None:
    for idx, entry in enumerate(history):
        first = parse_ts(entry["timestamp"])
        if first <= moment < first + timedelta(days=7):
            return idx
    return None


def _schedule_stamps(
    schedule: list[tuple[int, int, str, bool]], window_end: datetime
) -> list[dict[str, Any]]:
    last_day, last_hour, _, _ = max(schedule, key=lambda s: (s[0], s[1]))
    last_stamp = window_end.replace(minute=0, second=0, microsecond=0)
    events: list[dict[str, Any]] = []
    for day, hour, etype, merged in schedule:
        stamp = last_stamp - timedelta(days=last_day - day, hours=last_hour - hour)
        events.append(
            {
                "type": etype,
                "created_at": stamp.isoformat().replace("+00:00", "Z"),
                "merged_variant": merged,
            }
        )
    return events


COUNTED_EVENT_TYPES = {"IssuesEvent", "PullRequestEvent", "PushEvent"}


def apply_events_to_weeks(
    events: list[dict[str, Any]], history: list[dict[str, Any]], window_until: datetime
) -> tuple[list[dict[str, Any]] | None, list[str], dict[str, int]]:
    notes: list[str] = []
    outcomes: dict[str, int] = {
        "silent_upgraded": 0,
        "non_silent_may_cross": 0,
        "core_or_upper_kept": 0,
        "outside_window_ignored": 0,
    }
    new_hist = [dict(e) for e in history]
    added = {idx: 0 for idx in range(len(new_hist))}
    for ev in events:
        if ev["type"] not in COUNTED_EVENT_TYPES or ev.get("merged_variant"):
            continue
        ts = parse_ts(ev["created_at"])
        if ts > window_until:
            outcomes["outside_window_ignored"] += 1
            continue
        idx = week_containing(new_hist, ts)
        if idx is None:
            outcomes["outside_window_ignored"] += 1
            continue
        added[idx] += 1
    for idx, n in added.items():
        if n == 0:
            continue
        state = new_hist[idx]["state"]
        if state == "Silent":
            new_hist[idx] = {
                "state": state_from_count(n),
                "timestamp": new_hist[idx]["timestamp"],
            }
            outcomes["silent_upgraded"] += 1
        elif state == "Core":
            outcomes["core_or_upper_kept"] += 1
        else:
            outcomes["non_silent_may_cross"] += 1
    if outcomes["non_silent_may_cross"]:
        notes.append("weekly_contribution_counts_unavailable_may_cross_tier")
    if outcomes["outside_window_ignored"]:
        notes.append("events_after_snapshot_cutoff_excluded_from_calendar")
    return (new_hist, notes, outcomes)


def simulate_pack(
    features: dict[str, Any],
    states_rec: dict[str, Any] | None,
    activity_rec: dict[str, Any] | None,
    repos_after: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    new = dict(features)
    actions: list[dict[str, Any]] = []
    activity_null = features.get("activity_90d_total") is None
    state_null = features.get("state_graph_connectivity") is None
    if activity_null or state_null or activity_rec is None:
        actions.append(
            {
                "feature": "*",
                "action": "blocked",
                "units": 0,
                "reason": "null_activity_features_no_raw_material",
                "detail": "activity_90d_total is null"
                if activity_null
                else "state_graph_connectivity is null"
                if state_null
                else "no archived raw activity record",
            }
        )
        return (new, actions, False)
    ci = {
        c["source_type"]: c["payload"]
        for c in activity_rec["snapshot_capture"]["captured_inputs"]
    }
    ev_payload = ci["github_public_events_api"]
    window_end = parse_ts(ev_payload["until"])
    window_since = parse_ts(ev_payload["since"])
    history = None
    if states_rec is not None:
        history = (
            states_rec["snapshot_capture"]["captured_inputs"][0]["payload"].get(
                "history"
            )
            or []
        )
    if repos_after >= 1:
        schedule = [
            (0, 10, "IssuesEvent", False),
            (1, 11, "PullRequestEvent", False),
            (2, 12, "PushEvent", False),
            (3, 13, "PullRequestEvent", True),
        ]
        anchor_note = "anchored_at_window_tail"
        active_idx = (
            pick_active_week(history)
            if history and features.get("state_graph_connectivity") == 0.25
            else None
        )
        sim_events = _schedule_stamps(schedule, window_end)
        if active_idx is not None:
            week_start = parse_ts(history[active_idx]["timestamp"])
            last_day, last_hour, _, _ = max(schedule, key=lambda s: (s[0], s[1]))
            latest = (
                week_start + timedelta(days=last_day) + timedelta(hours=last_hour + 1)
            )
            if latest <= window_end:
                sim_events = []
                for day, hour, etype, merged in schedule:
                    stamp = (week_start + timedelta(days=day)).replace(
                        hour=hour, minute=0
                    )
                    sim_events.append(
                        {
                            "type": etype,
                            "created_at": stamp.isoformat().replace("+00:00", "Z"),
                            "merged_variant": merged,
                        }
                    )
                anchor_note = "placed_on_preferred_tail_week"
        for ev in sim_events:
            ts = parse_ts(ev["created_at"])
            assert window_since <= ts <= window_end, (
                f"simulated event outside window: {ev['created_at']} vs [{window_since}, {window_end}]"
            )
        events = list(ev_payload["events"]) + sim_events
        search = ci["github_issue_pr_search_counts"]
        pr_add = 1
        issue_add = 1
        contrib_add = 1
        denom_add = 1 + pr_add
        actions.append(
            {
                "feature": "pr_90d_count,pr_merged_rate",
                "action": "self_merged_pr",
                "units": 2 * pr_add,
                "billed_under": "contribution_action",
                "reason": "self_merged",
                "prerequisite": "own_repo",
                "pr_count": pr_add,
            }
        )
        actions.append(
            {
                "feature": "commit_90d_count,commit_merged_rate",
                "action": "one_default_branch_commit",
                "units": 1,
                "billed_under": "contribution_action",
                "reason": "counted_commit",
                "prerequisite": "own_repo",
                "note": "denominator_incremental_approximation: 1 default-branch commit + 1 PR-branch commit per PR",
            }
        )
        actions.append(
            {
                "feature": "activity_90d_total,burstiness_1h_max,activity_diversity",
                "action": "pack_events",
                "units": 1,
                "billed_under": "contribution_action",
                "reason": "issue_open_event_not_separately_billed_under_pack_issue_open",
            }
        )
        actions.append(
            {
                "feature": "*",
                "action": "email_verify_setup",
                "units": MAIN_SETUP_UNITS,
                "billed_under": "email_verify_setup",
                "reason": "one_time_per_account",
            }
        )
    else:
        schedule = [
            (0, 10, "IssueCommentEvent", False),
            (1, 11, "WatchEvent", False),
            (2, 12, "IssueCommentEvent", False),
            (3, 13, "WatchEvent", False),
            (4, 14, "IssuesEvent", False),
            (5, 15, "IssuesEvent", False),
        ]
        anchor_note = "anchored_at_window_tail"
        sim_events = _schedule_stamps(schedule, window_end)
        for ev in sim_events:
            ts = parse_ts(ev["created_at"])
            assert window_since <= ts <= window_end, (
                f"simulated event outside window: {ev['created_at']} vs [{window_since}, {window_end}]"
            )
        events = list(ev_payload["events"]) + sim_events
        search = ci["github_issue_pr_search_counts"]
        issue_add = DEGRADED_ISSUE_ADD
        actions.append(
            {
                "feature": "commit_90d_count,pr_90d_count,commit_merged_rate,pr_merged_rate",
                "action": "blocked",
                "units": 0,
                "reason": "public_repos_zero_after_c2",
                "prerequisite": "own_repo",
            }
        )
        actions.append(
            {
                "feature": "activity_90d_total,burstiness_1h_max,activity_diversity",
                "action": "four_engagement_plus_two_issue_events",
                "units": 6,
                "billed_under": "engagement_action",
                "reason": "2_comments_2_stars_billed_engagement_2_external_issues_billed_contribution",
                "billing_split": {"engagement_action": 4, "contribution_action": 2},
            }
        )
    em = summarize_public_activity_events(events)
    new["activity_90d_total"] = em["activity_90d_total"]
    new["burstiness_1h_max"] = em["burstiness_1h_max"]
    new["activity_diversity"] = compute_activity_diversity(
        em["activity_diversity_event_categories"],
        issue_90d_count=search["issue_90d_count"] + issue_add,
        pr_90d_count=search["pr_90d_count"] + (pr_add if repos_after >= 1 else 0),
    )
    if repos_after >= 1:
        pr_count = search["pr_90d_count"] + pr_add
        pr_merged = search["pr_merged_count"] + pr_add
        new["pr_90d_count"] = pr_count
        new["pr_merged_rate"] = pr_merged / max(pr_count, 1)
        contrib = ci["github_contribution_totals"]["commit_count"]
        denom = ci["github_commit_search_count"]["public_authored_commit_90d_count"]
        new["commit_90d_count"] = contrib + contrib_add
        new["commit_merged_rate"] = min(
            (contrib + contrib_add) / max(denom + denom_add, 1), 1.0
        )
        assert new["pr_90d_count"] == features["pr_90d_count"] + pr_add
        assert new["commit_90d_count"] == features["commit_90d_count"] + contrib_add
    state_notes: list[str] = [anchor_note]
    if history:
        new_hist, notes, outcomes = apply_events_to_weeks(
            sim_events, history, window_end
        )
        state_notes.extend(notes)
        if new_hist != history:
            m = compute_state_graph_metrics(new_hist)
            for k in (
                "state_graph_connectivity",
                "state_transition_entropy",
                "state_transition_edge_ratio",
            ):
                new[k] = m[k]
            changed_weeks = [
                i for i, (a, b) in enumerate(zip(history, new_hist)) if a != b
            ]
            actions.append(
                {
                    "feature": "state_graph_connectivity,state_transition_entropy,state_transition_edge_ratio",
                    "action": "weeks_updated_from_event_buckets",
                    "units": 0,
                    "billed_under": "pack_shared",
                    "week_indexes": changed_weeks,
                    "reason": "shared_with_pack_contribution_actions",
                    "note": "; ".join(state_notes),
                    "week_outcomes": outcomes,
                }
            )
        else:
            actions.append(
                {
                    "feature": "state_graph_connectivity,state_transition_entropy,state_transition_edge_ratio",
                    "action": "state_left_unchanged",
                    "units": 0,
                    "billed_under": "pack_shared",
                    "reason": notes[0]
                    if notes
                    else "no_counted_events_in_archived_weeks",
                    "note": "; ".join(state_notes),
                    "week_outcomes": outcomes,
                }
            )
    return (new, actions, True)


def sync_social_after_c2(
    features: dict[str, Any],
    c2m: dict[str, Any],
    prompt_followers: int,
    follow_rec: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    follow_block = c2m["following_count"]
    if (
        follow_block["action"] != "modify"
        or follow_block["after"] >= follow_block["before"]
    ):
        return (features, None)
    if follow_rec is None:
        return (
            features,
            {
                "feature": "social_graph_mutual,social_graph_score,following_count",
                "action": "unfollow_replay_unavailable_no_sets",
                "units": 0,
                "reason": "no_archived_follow_sets",
            },
        )
    sc = follow_rec["snapshot_capture"]["account_snapshot"]["social_graph"]
    followers = set(sc["followers"]["sample_logins"])
    following = set(sc["following"]["sample_logins"])
    followers_truncated = len(sc["followers"].get("sample_logins") or []) >= 200
    following_truncated = len(sc["following"].get("sample_logins") or []) >= 200
    before_following_profile = follow_block["before"]
    after_following_profile = follow_block["after"]
    budget = before_following_profile - after_following_profile
    removed_non_mutual = sorted(following - followers)[:budget]
    removed_mutual: list[str] = []
    remaining = set(following)
    for login in removed_non_mutual:
        remaining.discard(login)
    if len(removed_non_mutual) < budget:
        need = budget - len(removed_non_mutual)
        removed_mutual = sorted(followers & remaining)[:need]
        for login in removed_mutual:
            remaining.discard(login)
    k = len(removed_non_mutual) + len(removed_mutual)
    assert k == len(set(removed_non_mutual) | set(removed_mutual)), (
        "overlapping removal sets"
    )
    assert k <= len(following), "removal exceeds known following edges"
    m = compute_follow_social_metrics(followers, remaining)
    new = dict(features)
    new["social_graph_mutual"] = m["social_graph_mutual"]
    new["social_graph_score"] = m["social_graph_score"]
    audit = {
        "feature": "social_graph_mutual,social_graph_score,following_count",
        "action": "unfollows_replayed_on_sampled_sets",
        "units": k,
        "removed_non_mutual_logins": removed_non_mutual,
        "removed_mutual_logins": removed_mutual,
        "billed_under": "following_change",
        "reason": "user_directed_unfollow_policy",
        "budget": budget,
        "removed_non_mutual_count": len(removed_non_mutual),
        "removed_mutual_count": len(removed_mutual),
        "removed_edges_total": k,
        "before_following_profile": before_following_profile,
        "after_following_profile": before_following_profile - k,
        "sample_following_before": len(following),
        "sample_following_after": len(remaining),
        "sample_followers": len(followers),
        "sample_followers_truncated": followers_truncated,
        "sample_following_truncated": following_truncated,
        "before_mutual": features.get("social_graph_mutual"),
        "after_mutual": m["social_graph_mutual"],
    }
    return (new, audit)


def merge_joint_cost(
    c2a: dict[str, Any],
    pca_breakdown: dict[str, int],
    actual_unfollow_units: int | None = None,
) -> tuple[int, dict[str, int]]:
    joint = Counter(c2a.get("units_breakdown") or {})
    if actual_unfollow_units is not None:
        joint["following_change"] = actual_unfollow_units
    for k, v in pca_breakdown.items():
        joint[f"pca12_{k}"] = v
    return (sum(joint.values()), dict(joint))


def social_lower_bound(
    mutual: int | float, followers: int, following: int
) -> float | None:
    if not isinstance(mutual, (int, float)) or mutual <= 0:
        return None
    return mutual / (min(followers, 200) + min(following, 200))


def social_pair_unreachable(
    mutual: Any, score: Any, followers: int, following: int
) -> tuple[bool, float | None]:
    if not isinstance(mutual, (int, float)):
        return (False, None)
    if mutual > following:
        return (True, None)
    lb = social_lower_bound(mutual, followers, following)
    if lb is not None and isinstance(score, (int, float)) and (score < lb - 1e-12):
        return (True, lb)
    return (False, lb)
