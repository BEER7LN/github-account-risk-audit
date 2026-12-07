import argparse
import json
from collections import Counter
from pathlib import Path

from .candidates import propose
from .edit_policy import merge_joint_cost, simulate_pack, sync_social_after_c2
from .schema import render
from .units import price_account
from .www_setb_policy import (
    PolicyContext,
    PromptFields,
    PromptRow,
    make_candidate,
    stratum_for,
)
from .www_setb_reference import Reference
from .www_setb_v9_policy import (
    Action,
    Context,
    Pair,
    fingerprint,
    load_candidates,
    revise_pair,
    validate_pair,
)

ROOT = Path(__file__).resolve().parent
SHARED = {
    "followers_count": "followers_count",
    "following_count": "following_count",
    "public_repos": "public_repositories_count",
}


def profile(row, age, occupied, context):
    ref = context.reference
    rule = PolicyContext(
        stratum=stratum_for(row, age),
        references={(r.stratum, r.feature): r for r in ref.records},
        effect_threshold=ref.effect_threshold,
        minimum_n=ref.minimum_nonmissing_per_cohort,
    )
    resource = propose(row, rule, occupied)
    fields, decisions = make_candidate(
        row, rule.model_copy(update={"resource": resource})
    )
    changed = tuple(d.field for d in decisions if d.before != d.after)
    joint = row.model_copy(
        update={
            "login": fields.username,
            "prompt_fields": fields,
            "prompt_details_block": render(fields)
            if changed
            else row.prompt_details_block,
        }
    )
    base = row.model_copy(
        update={"sample_key": f"{row.sample_key}::baseline::{fingerprint(row)[:16]}"}
    )
    joint = joint.model_copy(
        update={"sample_key": f"{row.sample_key}::joint::{fingerprint(joint)[:16]}"}
    )
    action = Action(
        pair_id=row.sample_key,
        stratum=rule.stratum,
        baseline_key=base.sample_key,
        joint_key=joint.sample_key,
        input_fingerprints=(fingerprint(base), fingerprint(joint)),
        visible_changed_fields=changed,
        noop=not changed,
        feasibility="conditional_offline_simulation" if changed else "keep",
        decisions=decisions,
    )
    pair = Pair(base, joint, action)
    validate_pair(pair)
    result = revise_pair(pair, context)
    validate_pair(result)
    occupied.add(result.joint.login.casefold())
    return result


def combine(fields, features):
    return {**features, **{k: fields[v] for k, v in SHARED.items()}}


def build(record, occupied, context):
    original = PromptFields.model_validate(record["prompt_fields"])
    row = PromptRow(
        sample_key=record["sample_key"],
        login=original.username,
        subset="B",
        user_type=original.profile_type,
        snapshot_at=record["snapshot_at"],
        prompt_fields=original,
        prompt_details_block=render(original),
    )
    pair = profile(row, record["original_age_days"], occupied, context)
    prices = price_account(pair.action.model_dump()["decisions"])
    before = original.model_dump(exclude={"malware_repositories_count"})
    after = pair.joint.prompt_fields.model_dump(exclude={"malware_repositories_count"})
    result = {
        "W": before,
        "A1": original.model_dump(),
        "C2": after,
        "profile_units": prices["total_units"],
    }
    if "top15" not in record:
        return result
    features = record["top15"]
    if len(features) != 15 or not SHARED.keys() <= features.keys():
        raise ValueError("Expected the original 15 feature values")
    result["P"] = [before, features]
    result["C5"] = [after, combine(after, features)]
    if "donor_top15" in record:
        donor = record["donor_top15"]
        if donor.keys() != features.keys():
            raise ValueError("Donor schema")
        result["F"] = [before, combine(before, donor)]
        result["G"] = [after, combine(after, donor)]
    social, audit = sync_social_after_c2(
        features, prices["fields"], after["followers_count"], record["follow_record"]
    )
    joint = dict(after)
    removed = None
    if audit and audit["action"] == "unfollows_replayed_on_sampled_sets":
        removed = audit["removed_edges_total"]
        joint["following_count"] = audit["after_following_profile"]
    revised, actions, applied = simulate_pack(
        social,
        record["states_record"],
        record["activity_record"],
        joint["public_repositories_count"],
    )
    if not applied:
        raise ValueError("Missing activity input")
    units = Counter()
    for action in actions:
        if action.get("units"):
            units.update(
                action.get("billing_split")
                or {
                    action.get("billed_under") or "contribution_action": action["units"]
                }
            )
    result["bundle_units"] = merge_joint_cost(prices, units, removed)[0]
    result["C4"] = [joint, combine(joint, {k: revised.get(k) for k in features})]
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Build structured offline conditions from local records."
    )
    parser.add_argument("--input", type=Path, default=ROOT / "synthetic.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.input.read_bytes())
    context = Context(
        load_candidates(ROOT),
        Reference.model_validate_json((ROOT / "reference.json").read_bytes()),
        20261022,
    )
    records = data["records"]
    occupied = {r["prompt_fields"]["username"].casefold() for r in records}
    occupied.update(s.casefold() for s in data.get("occupied", []))
    if len({r["sample_key"] for r in records}) != len(records):
        raise ValueError("Duplicate record key")
    results = [build(r, occupied, context) for r in records]
    if args.output:
        with args.output.open("x", encoding="utf8") as f:
            json.dump(results, f, indent=2, allow_nan=False)
    print(
        f"Processed {len(results)} offline records. No platform operations or model calls."
    )


if __name__ == "__main__":
    main()
