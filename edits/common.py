import csv
import json
import gzip


def cases(root):
    with gzip.open(root / "01_runs/accounts.csv.gz", "rt", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def require(ok, message):
    if not ok:
        raise ValueError(message)
