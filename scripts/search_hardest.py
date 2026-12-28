"""Search for the hardest puzzles, starting from the ones in data/hardest.csv.

    python scripts/search_hardest.py --minutes 10

We always expand one of the best puzzles that we know: we compute its neighbors, and keep
the hard ones. The forcing bound is the score during the search, and the polytope is only
used for the puzzles which may be a record.
"""

import argparse
import csv
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

from sudokupolytope import canonical_form, difficulty, forcing_bound, to_string
from sudokupolytope.search import choose, expand

DATA = Path(__file__).parents[1] / "data"


def read_seeds(path, at_least):
    with open(path) as file:
        lines = [line for line in file if not line.startswith("#")]
    puzzles = [row["puzzle"] for row in csv.DictReader(lines)]
    pool = {to_string(canonical_form(p)): forcing_bound(p) for p in puzzles}
    return {p: bound for p, bound in pool.items() if bound >= at_least}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--minutes", type=float, default=10)
    parser.add_argument("--seeds", default=DATA / "hardest.csv")
    parser.add_argument("--at-least", type=int, default=190, help="smallest bound we keep")
    parser.add_argument("--limit", type=int, default=20_000, help="see search.neighbors")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--random-seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.random_seed)
    pool = read_seeds(args.seeds, args.at_least)
    done, best = set(), 0
    for puzzle in sorted(pool, key=pool.get, reverse=True)[:10]:
        best = max(best, difficulty(puzzle).score)
    print(f"{len(pool)} puzzles to start with, best score {best}")

    end = time.time() + 60 * args.minutes
    with ProcessPoolExecutor(args.workers) as executor:
        jobs = set()
        while time.time() < end and (jobs or len(done) < len(pool)):
            while len(jobs) < args.workers and len(done) < len(pool):
                puzzle = choose(pool, done, rng)
                done.add(puzzle)
                jobs.add(executor.submit(expand, (puzzle, args.at_least, args.limit)))
            finished, jobs = wait(jobs, return_when=FIRST_COMPLETED)
            for job in finished:
                for puzzle, bound in job.result().items():
                    if puzzle in pool:
                        continue
                    pool[puzzle] = bound
                    if bound > best:
                        score = difficulty(puzzle).score
                        if score > best:
                            best = score
                            print(f"score {score}  {puzzle}", flush=True)
        for job in jobs:
            job.cancel()
    print(f"{len(done)} puzzles expanded, {len(pool)} puzzles known, best score {best}")


if __name__ == "__main__":
    main()
