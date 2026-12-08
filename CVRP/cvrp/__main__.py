from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cvrp.instance import load_instance
from cvrp.solution import format_solution
from cvrp.solver import solve
from cvrp.validation import validate_solution


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Solve a CVRPLIB-style CVRP instance with a deterministic greedy heuristic."
    )
    parser.add_argument("instance", type=Path, help="input .vrp file")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="write the solution to this .sol file instead of standard output",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="allow replacing an existing output file",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        instance = load_instance(args.instance)
        routes = solve(instance)
        cost = validate_solution(instance, routes)
        solution_text = format_solution(routes, cost)

        if args.output is None:
            print(solution_text, end="")
        else:
            if args.output.exists() and not args.force:
                raise FileExistsError(
                    f"output file already exists: {args.output} (use --force to replace it)"
                )
            args.output.write_text(solution_text, encoding="utf-8")
            print(f"Solution cost: {cost}")
            print(f"Solution written to {args.output}")
        return 0
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
