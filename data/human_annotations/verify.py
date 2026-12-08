"""Check the unlinked annotation release with the Python standard library."""

import csv
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = ("Benign", "Likely Malicious", "Malicious", "Unknown")
FIELDS = ["annotation_id", "first_label", "second_label", "adjudicated_label", "final_label"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def kappa(pairs):
    left, right = map(Counter, zip(*pairs))
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    expected = sum(left[x] * right[x] for x in left) / n**2
    return (observed - expected) / (1 - expected)


def main():
    with (HERE / "annotations.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == FIELDS, "Unexpected columns")
        rows = list(reader)
    ids = {r["annotation_id"] for r in rows}
    require(len(ids) == len(rows) == 554, "Unexpected row or ID count")
    require(all(re.fullmatch("H[0-9a-f]{32}", i) for i in ids), "Invalid ID")
    paired, paths = [], Counter()
    changed = crossed = 0
    for r in rows:
        require(None not in r, "Unexpected cell")
        a, b, j, f = (r[field] for field in FIELDS[1:])
        require(a in LABELS and f in LABELS and (b == "" or b in LABELS), "Invalid label")
        if b:
            paired.append((a, b))
        if b and a != b:
            require(j == f, "Inconsistent adjudication")
            paths["joint_decision"] += 1
        else:
            require(j == "" and f == a, "Unexpected adjudication or final label")
            paths["agreed" if b else "single_rating"] += 1
            paths["agreed_Unknown"] += int(a == b == "Unknown")
        changed += int(a != f)
        crossed += int((a == "Benign") != (f == "Benign"))
    pairs = [(a, b) for a, b in paired if "Unknown" not in (a, b)]
    binary = [(a != "Benign", b != "Benign") for a, b in pairs]
    k3, k2 = kappa(pairs), kappa(binary)
    same = sum(a == b for a, b in pairs)
    require((len(paired), len(pairs), same) == (170, 164, 116), "Pair counts")
    for field, expected in zip(FIELDS[1:], (
        (286, 166, 96, 6), (83, 33, 48, 6), (22, 14, 12, 0), (295, 151, 102, 6)
    )):
        freq = Counter(r[field] for r in rows)
        require(tuple(freq[v] for v in LABELS) == expected, field)
    report = json.loads((HERE.parents[1] / "reported/reference_checks.json").read_bytes())["agreement"]
    require(dict(paths) == report["final_label_source"], "Decision paths")
    for key, value in {
        "accounts": len(rows), "double_rated": len(paired),
        "single_rated": len(rows) - len(paired), "determinate_pairs": len(pairs),
        "final_differs_from_first_rating": changed, "across_Benign_boundary": crossed,
        "kappa3": round(k3, 3), "kappa2": round(k2, 3),
    }.items():
        require(report["all"][key] == value, key)
    print(f"{len(rows)} records, {len(paired)} paired, {paths['joint_decision']} adjudicated.")
    print(f"Determinate agreement {same}/{len(pairs)}, Cohen's kappa {k3:.4f} (three classes), {k2:.4f} (binary).")


if __name__ == "__main__":
    main()
