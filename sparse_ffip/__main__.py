"""Command-line interface for the sparse FFIP compiler."""

import argparse
import json
from pathlib import Path

from .compiler import compile_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Integer layer specification (JSON)")
    parser.add_argument(
        "-o", "--output", required=True, type=Path, help="New output directory"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--lanes", type=int, default=8, help="Multiplier slots per layer (default: 8)"
    )
    group.add_argument(
        "--budget", type=int, help="Total multiplier slot budget for the network"
    )
    parser.add_argument("--matching", choices=["maximum", "greedy"], default="maximum")
    parser.add_argument(
        "--trials", type=int, default=16, help="Attempts per interval (default: 16)"
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=40000,
        help="Routing optimization steps per layer (default: 40000)",
    )
    args = vars(parser.parse_args())
    try:
        model = json.loads(args.pop("model").read_text(encoding="utf-8-sig"))
        result = compile_model(model, **args)
    except (ValueError, OverflowError, OSError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
