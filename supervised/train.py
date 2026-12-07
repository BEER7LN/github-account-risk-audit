import argparse
import gzip
import json
import shutil
import tempfile
from pathlib import Path
from e5_inputs import load_package


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--package", type=Path, required=True)
    args = parser.parse_args()
    root = args.package.resolve()
    data = load_package(root)
    if args.output is None:
        print(json.dumps(data.summary["counts"]))
        return
    from e5_cv import run_cv
    from e5b import run_e5b

    args.output.mkdir(parents=True, exist_ok=False)
    run_cv(data, args.output)
    with tempfile.TemporaryDirectory() as tmp:
        profiles = {}
        for tag in ("before", "after"):
            profiles[tag] = Path(tmp) / (tag + ".jsonl")
            with (
                gzip.open(
                    root / "05_supervised" / "inputs" / (tag + ".jsonl.gz"), "rb"
                ) as f,
                profiles[tag].open("wb") as dest,
            ):
                shutil.copyfileobj(f, dest)
        run_e5b(
            data,
            args.output,
            before_profiles=profiles["before"],
            after_profiles=profiles["after"],
            cutoff="2026-05-25T09:57:01Z",
        )


if __name__ == "__main__":
    main()
