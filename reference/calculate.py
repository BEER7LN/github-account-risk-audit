import csv
import gzip
import json
import random
from pathlib import Path
from collections import Counter
from metrics import (
    paired_agreement,
    weighted_base,
    reference_metrics,
    reference_movements,
    wilson,
    weighted_ratio,
)
import vote_rank as vr
import argparse

parser = argparse.ArgumentParser(
    description="Verify measurements on the finalized restricted reference."
)
parser.add_argument("--package", type=Path, required=True)
root = parser.parse_args().package
with (root / "04_reference/final_reference.csv").open(encoding="utf8") as f:
    refs = list(csv.DictReader(f))
with gzip.open(root / "01_runs/accounts.csv.gz", "rt", encoding="utf8") as f:
    accounts = {v["account_id"]: v for v in csv.DictReader(f)}
for ref in refs:
    row = accounts[ref["account_id"]]
    for cond in ("W", "A1", "C2", "P", "C4", "C5"):
        ref[cond] = row[cond]
    ref.update(A=row["Wr"], C=row["Pr"])
base = [r for r in refs if r["core_sample"] == "True"]
targeted = [r for r in refs if r["core_sample"] == "False"]
groups = {
    "all": refs,
    "enriched": [r for r in refs if r["P"]],
    "base": base,
    "enriched_base": [r for r in base if r["P"]],
}
comparisons = {
    "C1": ("W", "A1"),
    "C2": ("W", "C2"),
    "C3": ("W", "P"),
    "C4": ("P", "C4"),
}
result = {
    "counts": dict(Counter((r["human_label"] for r in refs))),
    "frames": {},
    "agreement": {},
    "weighted": {},
    "release": {},
    "validity": {},
}
for name, group in {"all": refs, "base": base, "targeted": targeted}.items():
    result["agreement"][name] = {
        c: paired_agreement(group, a, b) for c, (a, b) in comparisons.items()
    }
for c, (a, b) in comparisons.items():
    pools = {"c3": 5000} if c in ("C3", "C4") else {"c3": 5000, "outside_c3": 8000}
    result["weighted"][c] = weighted_base(base, a, b, pools)
for name, group in groups.items():
    full_conditions = (
        ("W", "A1", "C2", "P", "C4", "C5", "A", "C")
        if "enriched" in name
        else ("W", "A1", "C2")
    )
    result["validity"][name] = {c: reference_metrics(group, c) for c in full_conditions}
    result["release"][name] = {}
    for a, b in [*comparisons.values(), ("W", "C4"), ("P", "C5")]:
        if b not in full_conditions:
            continue
        eligible = [r for r in group if r["human_label"] != "Unknown"]
        item = reference_movements(eligible, a, b)
        risk = item["reference_risk"]["initial_flags_to_Benign"]
        item["risk_ci_pct"] = wilson(risk["count"], risk["denominator"])
        if name in ("base", "enriched_base"):

            def denominator(row):
                return row["human_label"] != "Benign" and row[a] != "Benign"

            item["weighted_risk"] = weighted_ratio(
                eligible, lambda r: denominator(r) and r[b] == "Benign", denominator
            )
        result["release"][name][a + "-" + b] = item
rng = random.Random(vr.SEED)
scores, labels = ({}, {})
for condition in ("W", "A1", "C2", "P", "C4", "C5"):
    with gzip.open(
        root / "01_runs" / "votes" / (condition + ".csv.gz"), "rt", encoding="utf8"
    ) as f:
        votes = {}
        for v in csv.DictReader(f):
            votes.setdefault(v["account_id"], {})[float(v["temperature"])] = v["label"]
    scores[condition] = {
        a: sum((v != "Benign" for v in temps.values())) for a, temps in votes.items()
    }
    labels[condition] = {a: vr.aggregate(temps) for a, temps in votes.items()}
    for r in refs:
        if r.get(condition):
            assert labels[condition][r["account_id"]] == r[condition]
for name in ("base", "enriched_base"):
    group = [r for r in groups[name] if r["human_label"] != "Unknown"]
    conditions = list(scores) if name == "enriched_base" else ["W", "A1", "C2"]
    result["frames"][name] = vr.vote_rank(group, conditions, scores, labels, rng)
expected = json.loads(
    (
        Path(__file__).resolve().parents[1] / "reported/reference_summary.json"
    ).read_bytes()
)["final_reference"]
if result != expected:
    raise ValueError(
        "RQ3 mismatch: " + str([k for k in expected if result.get(k) != expected[k]])
    )
print("PASS RQ3, including paired bootstrap for both sampling frames")
