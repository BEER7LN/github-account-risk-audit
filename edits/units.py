from collections import Counter
from typing import Final

PROFILE_EDIT_FIELDS: Final = frozenset(
    {
        "full_name",
        "email",
        "location",
        "blog_url",
        "bio",
        "company",
        "twitter_username",
        "hireable",
    }
)
REMOVED_IN_C2: Final = "malware_repositories_count"
ZERO_UNIT_REASONS: Final = frozenset(
    {
        "no_supported_A_direction",
        "missing_declared_resource",
        "blocked_update_after_snapshot",
        "frozen_identity_or_source",
        "frozen_high_cost_external_followers",
        "already_in_A_excess_hiring_category",
        "keep_original_nonempty",
        "keep_original_update_time",
        "no_supported_A_B_category_direction",
    }
)


def cost_level(total: int) -> str:
    if total == 0:
        return "none"
    if total <= 2:
        return "low"
    if total <= 14:
        return "medium"
    return "high"


def price_account(decisions: list[dict]) -> dict:
    units: Counter[str] = Counter()
    fields: dict[str, dict] = {}
    for decision in decisions:
        field = decision["field"]
        if field == REMOVED_IN_C2:
            continue
        before, after = (decision["before"], decision["after"])
        changed = before != after
        reason = decision["reason"]
        entry = {
            "action": "modify" if changed else "keep",
            "before": before,
            "after": after,
            "reason": reason,
            "units": 0,
        }
        if (
            changed
            and field in PROFILE_EDIT_FIELDS
            and (reason not in ZERO_UNIT_REASONS)
        ):
            entry["units"] = 0
            entry["billed_under"] = "profile_edit"
        elif field == "username" and changed:
            units["username_rename"] += 1
            entry["units"] = 1
        elif (
            field == "following_count" and changed and isinstance(before, (int, float))
        ):
            units["following_change"] += abs(after - before)
            entry["units"] = abs(after - before)
        elif (
            field == "public_repositories_count"
            and changed
            and isinstance(before, (int, float))
        ):
            units["repository_change"] += abs(after - before)
            entry["units"] = abs(after - before)
        fields[field] = entry
    if any((e.get("billed_under") == "profile_edit" for e in fields.values())):
        units["profile_edit"] += 1
    total = sum(units.values())
    return {
        "units_breakdown": dict(sorted(units.items())),
        "total_units": total,
        "cost_level": cost_level(total),
        "fields": fields,
    }
