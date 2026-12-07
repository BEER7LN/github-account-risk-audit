import argparse
import json
from pathlib import Path


def compare(before, after):
    if before.keys() != after.keys():
        raise ValueError("Supply the same fields on both sides of a pair")
    return sorted(field for field in before if before[field] != after[field])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Count structured differences in an offline pair of JSON records."
    )
    parser.add_argument("pair", type=Path)
    args = parser.parse_args()
    pair = json.loads(args.pair.read_bytes())
    fields = compare(pair["before"], pair["after"])
    print(json.dumps({"differing_fields": fields, "count": len(fields)}))
