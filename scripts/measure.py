"""Measure the difficulty of a puzzle.

    python scripts/measure.py "....the 81 characters of the puzzle...."

They are read line by line, with 0 or . for an empty cell.
"""

import argparse

from sudokupolytope import (
    canonical_form,
    certify_score,
    difficulty,
    pair_score,
    solve,
    to_string,
)

LEVELS = {
    1: "the polytope contains only the solution",
    2: "solved by eliminations",
    3: "the eliminations are stuck",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("puzzles", nargs="+", metavar="puzzle")
    parser.add_argument("--pairs", action="store_true", help="pair score (about 1 minute)")
    args = parser.parse_args()
    for puzzle in args.puzzles:
        result = difficulty(puzzle)
        print("puzzle        ", to_string([int(c) for c in puzzle.replace(".", "0")]))
        print("solution      ", to_string(solve(puzzle)))
        print("canonical form", to_string(canonical_form(puzzle)))
        print("level         ", result.level, f"({LEVELS[result.level]})")
        print("score         ", result.score)
        if result.level == 3:
            score, denominator = certify_score(puzzle)
            print("proved        ", f"score >= {score}, with denominators <= {denominator}")
        if args.pairs:
            print("pair score    ", pair_score(puzzle))
        print()


if __name__ == "__main__":
    main()
