from __future__ import annotations
import math
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

USER_STATE_LEVELS = ["Silent", "Observer", "Contributor", "Core"]
STATE_LEVEL_INDEX = {state: idx for idx, state in enumerate(USER_STATE_LEVELS)}


def parse_datetime(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        if value.endswith("Z"):
            value = value[:-1] + "+00:00"
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def compute_follow_social_metrics(
    followers: set[str], following: set[str]
) -> Dict[str, float | int | None]:
    mutual_edges = len(followers & following) if followers else 0
    total_edges = len(followers) + len(following)
    social_graph_score = mutual_edges / total_edges if total_edges else 0.0
    return {
        "social_graph_mutual": mutual_edges,
        "social_graph_score": social_graph_score,
    }


def build_state_sequence(history: List[Dict[str, Any]]) -> List[str]:
    sequence: List[Tuple[datetime, str]] = []
    for entry in history:
        state = str(entry.get("state") or "").strip()
        if not state:
            continue
        ts = parse_datetime(entry.get("timestamp"))
        sequence.append((ts or datetime.min.replace(tzinfo=timezone.utc), state))
    sequence.sort(key=lambda item: item[0])
    return [state for _, state in sequence]


def compute_state_graph_metrics(history: List[Dict[str, Any]]) -> Dict[str, Any]:
    sequence = build_state_sequence(history)
    if not sequence:
        return {
            "user_state_current": None,
            "state_graph_connectivity": None,
            "state_transition_entropy": None,
            "state_transition_edge_ratio": None,
            "state_transition_anomaly_index": None,
            "state_current_level": None,
        }
    current_state = sequence[-1]
    unique_states = set(sequence)
    node_ratio = len(unique_states) / len(USER_STATE_LEVELS)
    transition_counts: Counter = Counter()
    for idx in range(len(sequence) - 1):
        src = sequence[idx]
        dst = sequence[idx + 1]
        if src != dst:
            transition_counts[src, dst] += 1
    total_transitions = sum(transition_counts.values())
    if total_transitions:
        possible_edges = max(len(unique_states) * (len(unique_states) - 1), 1)
        edge_ratio = len(transition_counts) / possible_edges
        entropy = 0.0
        anomaly_penalty = 0.0
        for (src, dst), count in transition_counts.items():
            prob = count / total_transitions
            entropy -= prob * math.log2(prob)
            level_gap = abs(
                STATE_LEVEL_INDEX.get(src, 0) - STATE_LEVEL_INDEX.get(dst, 0)
            )
            if level_gap >= 2:
                anomaly_penalty += level_gap * prob
        connectivity = node_ratio * edge_ratio if edge_ratio else node_ratio
    else:
        edge_ratio = 0.0
        entropy = 0.0
        anomaly_penalty = 0.0
        connectivity = node_ratio
    return {
        "user_state_current": current_state,
        "state_graph_connectivity": connectivity,
        "state_transition_entropy": entropy,
        "state_transition_edge_ratio": edge_ratio,
        "state_transition_anomaly_index": anomaly_penalty,
        "state_current_level": STATE_LEVEL_INDEX.get(current_state),
    }


def floor_to_hour(dt: datetime) -> datetime:
    return dt.replace(minute=0, second=0, microsecond=0)


def _event_category(event_type: str) -> Optional[str]:
    if event_type == "PushEvent":
        return "commit"
    if event_type == "IssuesEvent":
        return "issue"
    if event_type == "PullRequestEvent":
        return "pr"
    if event_type in {
        "PullRequestReviewEvent",
        "PullRequestReviewCommentEvent",
        "IssueCommentEvent",
        "CommitCommentEvent",
    }:
        return "review_comment"
    if event_type == "WatchEvent":
        return "star"
    return None


def summarize_public_activity_events(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    activity_total = len(events)
    weekday_count = 0
    weekend_count = 0
    hourly_counter: Counter = Counter()
    categories: set[str] = set()
    for event in events:
        created_at = parse_datetime(event.get("created_at"))
        if created_at:
            if created_at.weekday() < 5:
                weekday_count += 1
            else:
                weekend_count += 1
            hourly_counter[floor_to_hour(created_at)] += 1
        category = _event_category(str(event.get("type") or ""))
        if category:
            categories.add(category)
    return {
        "activity_90d_total": activity_total,
        "weekday_activity_ratio": weekday_count / max(weekend_count, 1),
        "burstiness_1h_max": max(hourly_counter.values(), default=0),
        "activity_diversity_event_categories": categories,
    }


def compute_activity_diversity(
    event_categories: set[str], *, issue_90d_count: int, pr_90d_count: int
) -> int:
    categories = set(event_categories)
    if issue_90d_count > 0:
        categories.add("issue")
    if pr_90d_count > 0:
        categories.add("pr")
    return len(categories)
