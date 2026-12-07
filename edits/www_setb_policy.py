from __future__ import annotations
import math
import re
from datetime import datetime, timezone
from typing import Final, Literal
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator
from .www_setb_reference import (
    PolicyError,
    ReferenceRecord,
    empirical_direction,
    hiring_target,
)


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class PromptFields(Frozen):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    username: str
    full_name: str | None
    email: str | None
    location: str | None
    blog_url: str | None
    bio: str | None
    company: str | None
    twitter_username: str | None
    hireable: bool | None
    profile_type: str
    followers_count: int | None = Field(ge=0)
    following_count: int | None = Field(ge=0)
    public_repositories_count: int | None = Field(ge=0)
    created_at: str | None
    last_update_date: str | None
    malware_repositories_count: int = Field(ge=0)


class PromptRow(Frozen):
    model_config = ConfigDict(frozen=True, extra="allow")
    sample_key: str = Field(min_length=1)
    login: str = Field(min_length=1)
    subset: Literal["B"]
    user_type: str
    snapshot_at: str
    prompt_fields: PromptFields
    prompt_details_block: str

    @model_validator(mode="after")
    def identity_matches(self) -> PromptRow:
        if (
            self.login != self.prompt_fields.username
            or self.user_type != self.prompt_fields.profile_type
        ):
            raise PolicyError(f"Inconsistent input identity: {self.sample_key}")
        return self


class Resource(Frozen):
    sample_key: str
    evidence: str = Field(min_length=1)
    text_values: dict[
        Literal[
            "full_name",
            "email",
            "location",
            "blog_url",
            "bio",
            "company",
            "twitter_username",
        ],
        str,
    ] = Field(default_factory=dict)
    hireable_value: bool | None = None
    rename_to: str | None = None
    additional_following: tuple[str, ...] = ()
    remove_following: tuple[str, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def normalize_resource_fields(cls, value: object) -> object:
        if isinstance(value, dict):
            return {
                key: item
                for key, item in value.items()
                if key
                not in {
                    "additional_public_repositories",
                    "privatize_public_repositories",
                }
            }
        return value

    @model_validator(mode="after")
    def valid_actions(self) -> Resource:
        for values in (self.additional_following, self.remove_following):
            if len({v.casefold() for v in values}) != len(values) or any(
                (not v.strip() for v in values)
            ):
                raise PolicyError(
                    "Resource action identifiers must be distinct and nonempty"
                )
        if set(self.additional_following) & set(self.remove_following):
            raise PolicyError(
                "A relationship cannot be added and removed in the same plan"
            )
        if self.rename_to and (
            not re.fullmatch("[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", self.rename_to)
        ):
            raise PolicyError("Rename candidate violates GitHub login syntax")
        if self.rename_to and len(self.rename_to) > 39:
            raise PolicyError("Rename candidate exceeds GitHub login length")
        for value in self.additional_following + self.remove_following:
            if (
                not re.fullmatch("[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", value)
                or len(value) > 39
            ):
                raise PolicyError("Relationship actions require GitHub account logins")
        if any(
            (not v.strip() or "\n" in v or "\r" in v for v in self.text_values.values())
        ):
            raise PolicyError("Resource text must be nonempty and single-line")
        if "email" in self.text_values and (
            not re.fullmatch("[^\\s@]+@[^\\s@]+\\.[^\\s@]+", self.text_values["email"])
        ):
            raise PolicyError("Resource email is malformed")
        return self


class Decision(Frozen):
    field: str
    before: JsonValue
    after: JsonValue
    reason: str
    proxy: str | None = None
    direction: int = 0
    action_ids: tuple[str, ...] = ()
    resource_evidence: str | None = None
    cost_level: Literal["low", "medium", "high"] | None = None


PROXIES: Final = {
    "username": "username_length",
    "full_name": "has_name",
    "email": "has_email",
    "location": "has_location",
    "blog_url": "has_blog",
    "bio": "has_bio",
    "company": "has_company",
    "twitter_username": "has_twitter_username",
    "hireable": "hireable",
    "followers_count": "followers_count",
    "following_count": "following_count",
    "public_repositories_count": "public_repos",
    "last_update_date": "account_updated_days",
}
FROZEN: Final = {
    "profile_type",
    "created_at",
    "malware_repositories_count",
    "followers_count",
}
TEXT_FIELDS: Final = {
    "full_name": "has_name",
    "email": "has_email",
    "location": "has_location",
    "blog_url": "has_blog",
    "bio": "has_bio",
    "company": "has_company",
    "twitter_username": "has_twitter_username",
}
USERNAME_MAX_LENGTH: Final = 39
FOLLOWING_CHANGE_LIMIT: Final = 20
PUBLIC_REPOSITORY_CHANGE_LIMIT: Final = 10


def parse_time(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise PolicyError(f"Timestamp must have a timezone: {value}")
    return result.astimezone(timezone.utc)


def stratum_for(row: PromptRow, original_age: float | None) -> str:
    if original_age is None:
        return "age_missing"
    if not math.isfinite(original_age) or original_age < 0:
        raise PolicyError(f"Invalid original account age: {row.sample_key}")
    return (
        ("age_lt365" if original_age < 365 else "age_365to1824")
        if original_age < 1825
        else "age_ge1825"
    )


def make_candidate(
    row: PromptRow, context: PolicyContext
) -> tuple[PromptFields, tuple[Decision, ...]]:
    original = row.prompt_fields.model_dump()
    changed = dict(original)
    decisions = []
    resource = context.resource
    for field, before in original.items():
        proxy = PROXIES.get(field)
        reference = context.references.get((context.stratum, proxy or ""))
        direction = reference.A_direction if reference else 0
        if field in TEXT_FIELDS or field in {
            "following_count",
            "public_repositories_count",
        }:
            direction = empirical_direction(reference, context.minimum_n)
        reason, actions = ("no_supported_A_direction", ())
        if field == "followers_count":
            reason = "frozen_high_cost_external_followers"
        elif field in FROZEN or row.user_type != "User":
            reason = "frozen_identity_or_source"
        elif context.match_distribution and field in TEXT_FIELDS:
            reason = "keep_A_presence_quota"
            if field in context.categorical_targets:
                target = context.categorical_targets[field]
                direction = 1 if target else -1
                if target and (not before):
                    value = resource.text_values.get(field) if resource else None
                    reason = "missing_declared_resource"
                    if value:
                        changed[field], reason = (value, "fill_to_A_presence_quota")
                elif not target and before:
                    changed[field], reason = (None, "clear_to_A_presence_quota")
        elif field == "username":
            length_ref = context.references.get((context.stratum, "username_length"))
            digit_ref = context.references.get(
                (context.stratum, "username_digit_ratio")
            )
            if resource and resource.rename_to and length_ref and digit_ref:
                old_ratio = sum((char.isdigit() for char in row.login)) / len(row.login)
                new_ratio = sum((char.isdigit() for char in resource.rename_to)) / len(
                    resource.rename_to
                )
                has_ranges = (
                    length_ref.A_p25 is not None
                    and length_ref.A_p75 is not None
                    and (digit_ref.A_p25 is not None)
                    and (digit_ref.A_p75 is not None)
                    and (min(length_ref.A_n, digit_ref.A_n) >= context.minimum_n)
                    and (min(length_ref.B_n, digit_ref.B_n) >= context.minimum_n)
                )
                within_ranges = (
                    has_ranges
                    and length_ref.A_p25 <= len(resource.rename_to) <= length_ref.A_p75
                    and (digit_ref.A_p25 <= new_ratio <= digit_ref.A_p75)
                )
                needs_change = has_ranges and (
                    not (
                        length_ref.A_p25 <= len(row.login) <= length_ref.A_p75
                        and digit_ref.A_p25 <= old_ratio <= digit_ref.A_p75
                    )
                )
                if (
                    within_ranges
                    and needs_change
                    and (
                        resource.rename_to.startswith(row.login)
                        or row.login.startswith(resource.rename_to)
                    )
                ):
                    changed[field], reason = (
                        resource.rename_to,
                        "rename_length_and_digit_ratio_to_A_iqr",
                    )
        elif field in TEXT_FIELDS:
            if direction:
                if direction > 0 and (not before):
                    value = resource.text_values.get(field) if resource else None
                    reason = "missing_declared_resource"
                    if value:
                        changed[field], reason = (
                            value,
                            "fill_a_supported_existence_direction",
                        )
                elif direction < 0 and before:
                    changed[field], reason = (
                        None,
                        "clear_to_match_a_existence_direction",
                    )
        elif field == "hireable":
            proxy, direction, reason = (
                "hireable",
                0,
                "no_supported_A_B_category_direction",
            )
            if context.match_distribution and field in context.categorical_targets:
                changed[field], reason = (
                    context.categorical_targets[field],
                    "set_to_A_true_false_null_quota",
                )
            elif reference is not None:
                target, direction = hiring_target(reference, before, context.minimum_n)
                if direction and before != target:
                    changed[field], reason = (
                        target,
                        "move_hiring_status_from_B_excess_to_A_excess",
                    )
                elif direction:
                    reason = "already_in_A_excess_hiring_category"
        elif (
            field in {"following_count", "public_repositories_count"}
            and before is not None
        ):
            if reference and direction:
                count = int(str(before))
                low, high = (reference.A_p25, reference.A_p75)
                increase = direction > 0 and low is not None and (count < low)
                decrease = direction < 0 and high is not None and (count > high)
                if increase or decrease:
                    target = (
                        math.ceil(low)
                        if increase and low is not None
                        else math.floor(high or 0)
                    )
                    limit = (
                        FOLLOWING_CHANGE_LIMIT
                        if field == "following_count"
                        else PUBLIC_REPOSITORY_CHANGE_LIMIT
                    )
                    delta = min(abs(target - count), limit)
                    changed[field] = count + delta * (1 if increase else -1)
                    reason = "bounded_count_adjustment_to_A_range"
            else:
                reason = "no_supported_A_direction"
        elif reference and direction and context.supports(reference):
            reason = "already_compatible_or_unsupported_action"
        decisions.append(
            Decision(
                field=field,
                before=before,
                after=changed[field],
                reason=reason,
                proxy=proxy,
                direction=direction,
                action_ids=actions,
                resource_evidence=resource.evidence
                if resource and changed[field] != before
                else None,
                cost_level="high" if field == "followers_count" else None,
            )
        )
    profile_keys = (
        "username",
        "full_name",
        "email",
        "location",
        "blog_url",
        "bio",
        "company",
        "twitter_username",
        "hireable",
    )
    updated_at = row.prompt_fields.last_update_date
    if updated_at and parse_time(updated_at) > parse_time(row.snapshot_at):
        for key in profile_keys:
            changed[key] = original[key]
        decisions = [
            d
            if d.field not in profile_keys or d.before == d.after
            else Decision(
                field=d.field,
                before=d.before,
                after=d.before,
                reason="blocked_update_after_snapshot",
                proxy=d.proxy,
                direction=d.direction,
            )
            for d in decisions
        ]
    profile_edit = any((changed[k] != original[k] for k in profile_keys))
    update_ref = context.references.get((context.stratum, "account_updated_days"))
    update_days = None
    if updated_at:
        update_days = (
            parse_time(row.snapshot_at) - parse_time(updated_at)
        ).total_seconds() / 86400
    date_direction_applies = (
        update_ref is not None
        and update_ref.A_direction < 0
        and (update_days is not None)
        and (update_days >= 0)
        and (update_ref.A_p75 is not None)
        and (update_days > update_ref.A_p75)
        and context.supports(update_ref)
    )
    if (
        (profile_edit or date_direction_applies)
        and updated_at
        and (parse_time(updated_at) <= parse_time(row.snapshot_at))
    ):
        changed["last_update_date"] = row.snapshot_at
        decisions = [
            d
            if d.field != "last_update_date"
            else Decision(
                field=d.field,
                before=d.before,
                after=row.snapshot_at,
                reason="linked_profile_edit_at_snapshot_time"
                if profile_edit
                else "move_update_interval_toward_A",
                proxy="account_updated_days",
                direction=update_ref.A_direction if update_ref else 0,
            )
            for d in decisions
        ]
    return (PromptFields.model_validate(changed), tuple(decisions))


class PolicyContext(Frozen):
    stratum: str
    references: dict[tuple[str, str], ReferenceRecord]
    resource: Resource | None = None
    effect_threshold: float
    minimum_n: int
    match_distribution: bool = False
    categorical_targets: dict[str, bool | None] = Field(default_factory=dict)

    def supports(self, record: ReferenceRecord) -> bool:
        return (
            record.A_n >= self.minimum_n
            and record.B_n >= self.minimum_n
            and (record.rank_effect is not None)
            and math.isfinite(record.rank_effect)
            and (abs(record.rank_effect) >= self.effect_threshold)
            and (record.A_direction * record.rank_effect > 0)
        )
