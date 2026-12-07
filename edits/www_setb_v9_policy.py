from __future__ import annotations
import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal
from urllib.parse import urlsplit
from pydantic import Field, TypeAdapter, model_validator
from .schema import render
from .schema import Action as SourceAction
from .www_setb_policy import (
    Decision,
    Frozen,
    PolicyContext,
    PromptFields,
    PromptRow,
    parse_time,
)
from .www_setb_reference import PolicyError, Reference

PROFILE_KEYS: Final = (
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


class CandidateLists(Frozen):
    bios: tuple[str, ...] = Field(min_length=1)
    blog_url_templates: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_candidates(self) -> CandidateLists:
        for values in (self.bios, self.blog_url_templates):
            if len(set(values)) != len(values) or any(
                (
                    not value.strip()
                    or value != value.strip()
                    or "\n" in value
                    or ("\r" in value)
                    for value in values
                )
            ):
                raise PolicyError(
                    "Candidates must be unique, nonempty, single-line strings"
                )
        for template in self.blog_url_templates:
            url = urlsplit(template.replace("{username}", "test-account"))
            if (
                template.count("{username}") != 1
                or url.scheme != "https"
                or (not url.hostname)
                or ("{" in url.geturl())
                or ("}" in url.geturl())
            ):
                raise PolicyError(f"Invalid Blog URL template: {template}")
        return self


class Selection(Frozen):
    field: Literal["bio", "blog_url"]
    list_entry: int = Field(ge=1)
    template: str
    value: str


class Action(SourceAction):
    stratum: str
    decisions: tuple[Decision, ...]
    v9_selections: tuple[Selection, ...] = ()
    v9_source_joint_key: str = ""
    v9_future_timestamp_rebased: bool = False


@dataclass(frozen=True, slots=True)
class Pair:
    baseline: PromptRow
    joint: PromptRow
    action: Action


@dataclass(frozen=True, slots=True)
class Context:
    candidates: CandidateLists
    reference: Reference
    seed: int


def load_candidates(directory: Path) -> CandidateLists:
    adapter = TypeAdapter(tuple[str, ...])
    return CandidateLists(
        bios=adapter.validate_json(
            (directory / "bios.json").read_text(encoding="utf-8")
        ),
        blog_url_templates=adapter.validate_json(
            (directory / "blog_url_templates.json").read_text(encoding="utf-8")
        ),
    )


def fingerprint(row: PromptRow) -> str:
    return hashlib.sha256(
        f"{row.login}\x00{row.prompt_details_block}".encode()
    ).hexdigest()


def update_decision(pair: Pair, fields: PromptFields, reference: Reference) -> Decision:
    row = pair.baseline
    before = row.prompt_fields.last_update_date
    original, revised = (row.prompt_fields.model_dump(), fields.model_dump())
    edited = any((original[key] != revised[key] for key in PROFILE_KEYS))
    context = PolicyContext(
        stratum=pair.action.stratum,
        references={(r.stratum, r.feature): r for r in reference.records},
        effect_threshold=reference.effect_threshold,
        minimum_n=reference.minimum_nonmissing_per_cohort,
    )
    record = context.references.get((context.stratum, "account_updated_days"))
    days = (
        (parse_time(row.snapshot_at) - parse_time(before)).total_seconds() / 86400
        if before
        else None
    )
    independent = (
        record is not None
        and record.A_direction < 0
        and (days is not None)
        and (days >= 0)
        and (record.A_p75 is not None)
        and (days > record.A_p75)
        and context.supports(record)
    )
    reason = "keep_original_update_time"
    if independent:
        reason = "move_update_interval_toward_A"
    if edited:
        reason = "linked_profile_edit_at_snapshot_time"
    return Decision(
        field="last_update_date",
        before=before,
        after=row.snapshot_at if edited or independent else before,
        reason=reason,
        proxy="account_updated_days",
        direction=record.A_direction if record else 0,
    )


def revise_pair(pair: Pair, context: Context) -> Pair:
    original = pair.baseline.prompt_fields
    revised = pair.joint.prompt_fields.model_dump()
    decisions = {decision.field: decision for decision in pair.action.decisions}
    selections: list[Selection] = []
    for field, before, candidates, filename in (
        ("bio", original.bio, context.candidates.bios, "bios.json"),
        (
            "blog_url",
            original.blog_url,
            context.candidates.blog_url_templates,
            "blog_url_templates.json",
        ),
    ):
        value, evidence, actions = (before, None, ())
        reason = "keep_original_nonempty"
        if before is None or not before.strip():
            rng = random.Random(f"{context.seed}\x00{pair.action.pair_id}\x00{field}")
            index = rng.randrange(len(candidates))
            template = candidates[index]
            value = template.replace("{username}", pair.joint.login)
            selections.append(
                Selection(
                    field=field, list_entry=index + 1, template=template, value=value
                )
            )
            evidence = f"{filename}#entry={index + 1}"
            actions = (f"{field}:list_entry:{index + 1}",)
            reason = "fill_original_empty_from_curated_list"
        revised[field] = value
        decisions[field] = Decision(
            field=field,
            before=before,
            after=value,
            reason=reason,
            proxy="has_bio" if field == "bio" else "has_blog",
            direction=0,
            action_ids=actions,
            resource_evidence=evidence,
            cost_level="low" if value != before else None,
        )
    date = update_decision(
        pair, PromptFields.model_validate(revised), context.reference
    )
    revised["last_update_date"] = date.after
    decisions[date.field] = date
    fields = PromptFields.model_validate(revised)
    changed = tuple(
        (key for key, value in original.model_dump().items() if value != revised[key])
    )
    joint = pair.joint.model_copy(
        update={"prompt_fields": fields, "prompt_details_block": render(fields)}
    )
    joint = joint.model_copy(
        update={
            "sample_key": f"{pair.action.pair_id}::joint::{fingerprint(joint)[:16]}"
        }
    )
    updated = original.last_update_date
    action = pair.action.model_copy(
        update={
            "joint_key": joint.sample_key,
            "input_fingerprints": (fingerprint(pair.baseline), fingerprint(joint)),
            "visible_changed_fields": changed,
            "noop": not changed,
            "feasibility": "conditional_offline_simulation" if changed else "keep",
            "decisions": tuple((decisions[key] for key in original.model_dump())),
            "v9_selections": tuple(selections),
            "v9_source_joint_key": pair.joint.sample_key,
            "v9_future_timestamp_rebased": bool(
                updated
                and parse_time(updated) > parse_time(pair.baseline.snapshot_at)
                and (fields.last_update_date == pair.baseline.snapshot_at)
            ),
        }
    )
    return Pair(baseline=pair.baseline, joint=joint, action=action)


def validate_pair(pair: Pair) -> None:
    baseline, joint, action = (pair.baseline, pair.joint, pair.action)
    if (baseline.sample_key, joint.sample_key) != (
        action.baseline_key,
        action.joint_key,
    ):
        raise PolicyError(f"Pairing mismatch: {action.pair_id}")
    if action.input_fingerprints != (fingerprint(baseline), fingerprint(joint)):
        raise PolicyError(f"Input fingerprint mismatch: {action.pair_id}")
    if baseline.snapshot_at != joint.snapshot_at:
        raise PolicyError(f"Snapshot mismatch: {action.pair_id}")
    for row in (baseline, joint):
        if render(row.prompt_fields).rstrip("\n") != row.prompt_details_block.rstrip(
            "\n"
        ):
            raise PolicyError(f"Rendered fields mismatch: {row.sample_key}")
    original, revised = (
        baseline.prompt_fields.model_dump(),
        joint.prompt_fields.model_dump(),
    )
    changed = {key for key in original if original[key] != revised[key]}
    if set(action.visible_changed_fields) != changed or action.noop != (not changed):
        raise PolicyError(f"Changed-field ledger mismatch: {action.pair_id}")
    if (
        len(action.decisions) != len(original)
        or {d.field for d in action.decisions} != original.keys()
        or any(
            (
                d.before != original[d.field] or d.after != revised[d.field]
                for d in action.decisions
            )
        )
    ):
        raise PolicyError(f"Decision ledger mismatch: {action.pair_id}")
