import argparse
import json
from pathlib import Path

from route_editing.library import build_reaction_library


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--route-dir", type=Path, required=True)
    parser.add_argument("--glob", default="**/*.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.route_dir.is_dir():
        raise FileNotFoundError(args.route_dir)
    branches, report = build_reaction_library(args.route_dir.glob(args.glob))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"branches": branches}, indent=2), encoding="utf-8")
    report["output"] = str(args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
