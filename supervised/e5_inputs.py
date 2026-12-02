from __future__ import annotations
import csv
import gzip
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

INPUTS = (
    "04_reference/final_reference.csv",
    "01_runs/accounts.csv.gz",
    "03_pca/ab_prepared.csv.gz",
    "03_pca/ab_schema.json",
    "05_supervised/c5_outcomes.csv",
    "02_edits/inputs/C5.jsonl.gz",
)
SHARED3 = ("followers_count", "following_count", "public_repos")
LABELS = ("Benign", "Likely Malicious", "Malicious")
EXPECTED_COUNTS = {
    "V": 295,
    "V_positive": 101,
    "T": 251,
    "T_positive": 151,
    "VP": 147,
    "VP_positive": 53,
    "frame_5000": 5000,
    "Rstar": 4831,
}
EXPECTED_V_CELLS = {"c3|0": 94, "c3|1": 53, "outside_c3|0": 100, "outside_c3|1": 48}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(
    path: Path, required: tuple[str, ...], *, gz: bool = False, only_A: bool = False
) -> dict[str, dict[str, str]]:
    opener = gzip.open if gz else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not set(required) <= set(reader.fieldnames):
            raise ValueError(
                f"Missing columns in {path}: {set(required) - set(reader.fieldnames or [])}"
            )
        records = {}
        seen = set()
        for row in reader:
            key = row["account_id"]
            if not key or key in seen:
                raise ValueError(f"Duplicate or blank account_id in {path}: {key!r}")
            seen.add(key)
            if not only_A or key.startswith("A"):
                records[key] = row
    return records


def read_jsonl_gz(path: Path) -> dict[str, dict]:
    records = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            row = json.loads(line)
            key = row["account_id"]
            if not key or key in records:
                raise ValueError(
                    f"Duplicate or blank account_id at {path}:{number}: {key!r}"
                )
            records[key] = row
    return records


def target(label: str) -> int:
    if label not in LABELS:
        raise ValueError(f"Indeterminate human label: {label!r}")
    return int(label != "Benign")


def transformed(value: object, logarithmic: bool) -> float:
    raw = float(value)
    if not math.isfinite(raw):
        raise ValueError(f"Nonfinite transform input: {value!r}")
    result = math.log1p(max(raw, 0.0)) if logarithmic else raw
    if not math.isfinite(result):
        raise ValueError(f"Nonfinite transformed value: {value!r}")
    return result


@dataclass
class Package:
    root: Path
    hashes: dict[str, str]
    schema: dict
    arms: dict[str, list[str]]
    log1p: set[str]
    features: dict[str, dict[str, str]]
    outcomes: dict[str, dict[str, str]]
    reference: dict[str, dict[str, str]]
    c5: dict[str, dict[str, str]]
    inputs: dict[str, dict]
    populations: dict[str, list[str]]
    summary: dict


def load_package(root: Path, expected_hashes: dict[str, str] | None = None) -> Package:
    root = root.resolve()
    hashes = {name: digest(root / name) for name in INPUTS}
    if expected_hashes is not None and hashes != expected_hashes:
        raise ValueError(
            f"E5 input SHA-256 mismatch: {[(k, expected_hashes.get(k), v) for k, v in hashes.items() if expected_hashes.get(k) != v]}"
        )
    schema = json.loads((root / INPUTS[3]).read_text(encoding="utf-8"))
    names, top15 = (list(schema["feature_names"]), list(schema["frozen_top15"]))
    if (
        len(names) != len(set(names))
        or len(names) != 35
        or len(top15) != len(set(top15))
        or (len(top15) != 15)
        or (not set(top15) <= set(names))
        or (not set(SHARED3) <= set(top15))
    ):
        raise ValueError(
            "E5 schema must have 35 unique features and 15 unique frozen fields, including shared3"
        )
    meta = schema["feature_schema"]
    if len(meta) != 35 or {r["name"] for r in meta} != set(names):
        raise ValueError("Schema feature_schema must contain the 35 named fields")
    log1p = {r["name"] for r in meta if r.get("log1p")}
    added12 = [name for name in top15 if name not in SHARED3]
    arms = {
        "shared3": list(SHARED3),
        "added12": added12,
        "top15": top15,
        "all35": names,
    }
    if len(added12) != 12 or "account_updated_days" not in names:
        raise ValueError("Unexpected E5 feature arms")
    if any((not isinstance(row.get("log1p"), bool) for row in meta)):
        raise ValueError("Schema log1p metadata must be explicit booleans")
    features = read_csv(root / INPUTS[2], ("account_id", *names), gz=True, only_A=True)
    outcomes = read_csv(
        root / INPUTS[1], ("account_id", "fewshot", "W", "A1", "C2", "P", "C4"), gz=True
    )
    reference = read_csv(
        root / INPUTS[0], ("account_id", "pool", "core_sample", "human_label")
    )
    c5 = read_csv(root / INPUTS[4], ("account_id", "C5"))
    inputs = read_jsonl_gz(root / INPUTS[5])
    for account in inputs:
        if account not in outcomes:
            raise ValueError(f"C5 input without outcome ID {account}")
        if set(inputs[account]["top15"]) != set(top15) or set(
            inputs[account]["P_top15"]
        ) != set(top15):
            raise ValueError(f"C5 input top15 keys mismatch for {account}")
        if any(
            (
                inputs[account]["top15"][name] != inputs[account]["P_top15"][name]
                for name in added12
            )
        ):
            raise ValueError(
                f"C5 edited input changed an added12 feature for {account}"
            )
    if set(c5) != set(inputs):
        raise ValueError("C5 outcomes and C5 input IDs must coincide")
    if any((a not in outcomes for a in reference)):
        raise ValueError("Human reference has accounts without account_outcomes")
    if any((a not in outcomes or outcomes[a]["fewshot"] != "0" for a in c5)):
        raise ValueError("C5 outcomes must match non-few-shot account IDs")

    def eligible(account: str) -> bool:
        return (
            outcomes[account]["fewshot"] == "0"
            and reference[account]["human_label"] in LABELS
            and (account in features)
        )

    v = sorted(
        (a for a in reference if eligible(a) and reference[a]["core_sample"] == "True")
    )
    t = sorted(
        (a for a in reference if eligible(a) and reference[a]["core_sample"] != "True")
    )
    vp = [a for a in v if reference[a]["pool"] == "c3"]
    if (
        set(v) & set(t)
        or any((outcomes[a]["P"] == "" for a in vp))
        or any((outcomes[a]["P"] != "" for a in v if a not in vp))
    ):
        raise ValueError("V/T/VP population definition mismatch")
    frame = sorted(
        (a for a, r in outcomes.items() if r["fewshot"] == "0" and r["P"] != "")
    )
    if len(frame) != 5000 or set(frame) != set(c5):
        raise ValueError(
            "C3 frame and C5 outcomes must be exactly the same 5,000 accounts"
        )
    rstar = [a for a in frame if a in features and a not in set(v)]
    counts = {
        "V": len(v),
        "V_positive": sum((target(reference[a]["human_label"]) for a in v)),
        "T": len(t),
        "T_positive": sum((target(reference[a]["human_label"]) for a in t)),
        "VP": len(vp),
        "VP_positive": sum((target(reference[a]["human_label"]) for a in vp)),
        "frame_5000": len(frame),
        "Rstar": len(rstar),
    }
    if counts != EXPECTED_COUNTS:
        raise ValueError(
            f"E5 frozen population mismatch: {counts} != {EXPECTED_COUNTS}"
        )
    cells = {
        f"{pool}|{y}": sum(
            (
                reference[a]["pool"] == pool
                and target(reference[a]["human_label"]) == y
                for a in v
            )
        )
        for pool in ("c3", "outside_c3")
        for y in (0, 1)
    }
    if (
        cells != EXPECTED_V_CELLS
        or len(set(rstar) & set(t)) != 137
        or len(set(frame) - set(features)) != 22
    ):
        raise ValueError("E5 pool, overlap, or prepared-feature exclusions mismatch")
    if any((reference[a]["pool"] not in ("c3", "outside_c3") for a in v + t)):
        raise ValueError("Unexpected pool in the human reference")
    if any((outcomes[a]["fewshot"] != "0" for a in v + t + rstar)):
        raise ValueError("Few-shot examples cannot enter E5 evaluation")
    for account in v + t + rstar:
        for name in names:
            value = float(features[account][name])
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite prepared feature {account}:{name}")
    for account in v:
        if outcomes[account]["W"] not in LABELS:
            raise ValueError(f"Missing W label for V account {account}")
    for account in vp:
        if (
            any((outcomes[account][name] not in LABELS for name in ("P", "C4")))
            or c5[account]["C5"] not in LABELS
        ):
            raise ValueError(f"Missing LLM label for VP account {account}")
    for account in rstar:
        if outcomes[account]["P"] not in LABELS or c5[account]["C5"] not in LABELS:
            raise ValueError(f"Missing LLM label for Rstar account {account}")
    worst, checked, missing = (0.0, 0, 0)
    for account in frame:
        if account not in features:
            continue
        for name in top15:
            value = inputs[account]["P_top15"][name]
            if value is None:
                missing += 1
                continue
            diff = abs(
                transformed(value, name in log1p) - float(features[account][name])
            )
            worst = max(worst, diff)
            checked += 1
    if checked != 4978 * 15 or missing or worst > 1e-08:
        raise ValueError(
            f"Original top15 transform replay failed: checked={checked}, missing={missing}, max_abs_error={worst}"
        )
    summary = {
        "counts": counts,
        "V_pool_by_y": cells,
        "Rstar_exclusions": {"no_prepared_features": 22, "in_training_set_V": 147},
        "Rstar_overlap_with_T": 137,
        "top15_transform_replay": {
            "values_checked": checked,
            "raw_None": missing,
            "max_abs_error": worst,
        },
    }
    return Package(
        root,
        hashes,
        schema,
        arms,
        log1p,
        features,
        outcomes,
        reference,
        c5,
        inputs,
        {"V": v, "T": t, "VP": vp, "Rstar": rstar},
        summary,
    )


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict | list) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
