"""Compute the difficulty of public lists of puzzles.

The lists are collected in https://github.com/t-dillon/tdoku (file data.zip):

    git clone --depth 1 https://github.com/t-dillon/tdoku
    unzip tdoku/data.zip -d lists
    python scripts/compute_statistics.py lists/data

This writes data/statistics.json (random samples of the lists), and prints the puzzles of the
forum with the largest score. There is no sampling here: an upper bound of the score is
computed for the 2.1 million puzzles, and the score for all the ones which may be in the
ranking.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sudokupolytope import canonical_form, difficulty, forcing_bound, parse, to_string
from sudokupolytope.forcing import singles
from sudokupolytope.grid import POPCOUNT

DATA = Path(__file__).parents[1] / "data"
LISTS = {
    "Random": "puzzles1_unbiased",
    "17 clues": "puzzles2_17_clue",
    "Top 1465": "puzzles3_magictour_top1465",
    "Forum, 2011": "puzzles6_forum_hardest_1106",
    "Forum, 2019, rating > 11": "puzzles5_forum_hardest_1905_11+",
}
RANKING = ("puzzles4_forum_hardest_1905", "puzzles6_forum_hardest_1106")


def read(path):
    with open(path) as file:
        lines = [line.strip() for line in file if not line.startswith("#")]
    return [line for line in lines if len(line) == 81]


def singles_bound(puzzle):
    """Return an upper bound for the score, in a few microseconds."""
    return int(POPCOUNT[singles(parse(puzzle))].sum()) - 81


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--sample", type=int, default=1000)
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    statistics = {}
    with ProcessPoolExecutor() as executor:
        for name, file in LISTS.items():
            puzzles = read(args.directory / file)
            size = min(args.sample, len(puzzles))
            sample = [puzzles[i] for i in rng.choice(len(puzzles), size, replace=False)]
            results = list(executor.map(difficulty, sample, chunksize=10))
            statistics[name] = {
                "puzzles": len(puzzles),
                "sample": size,
                "levels": [sum(r.level == level for r in results) for level in (1, 2, 3)],
                "scores": sorted(r.score for r in results if r.level == 3),
            }
            print(name, statistics[name]["levels"], flush=True)
        with open(DATA / "statistics.json", "w") as file:
            json.dump(statistics, file)

        puzzles = sorted({p for name in RANKING for p in read(args.directory / name)})
        bounds = np.array(list(executor.map(singles_bound, puzzles, chunksize=2000)))

    ranking = {}
    for n in np.argsort(-bounds):
        scores = sorted((score for score, _ in ranking.values()), reverse=True)
        worst = scores[args.top - 1] if len(scores) >= args.top else 0
        if bounds[n] < worst:
            break
        if forcing_bound(puzzles[n]) >= worst:
            form = to_string(canonical_form(puzzles[n]))
            if form not in ranking:
                ranking[form] = (difficulty(puzzles[n]).score, puzzles[n])
    for score, puzzle in sorted(ranking.values(), reverse=True)[: args.top]:
        print(score, puzzle)


if __name__ == "__main__":
    main()
