import csv
import runpy
from fractions import Fraction
from pathlib import Path

import numpy as np

from sudokupolytope import (
    canonical_form,
    certify_score,
    difficulty,
    pair_bound,
    parse,
    to_string,
)
from sudokupolytope.grid import solutions

DATA = Path(__file__).parents[1] / "data"


def read():
    with open(DATA / "hardest.csv") as file:
        return list(csv.DictReader(line for line in file if not line.startswith("#")))


def test_hardest():
    rows = read()
    assert len({to_string(canonical_form(row["puzzle"])) for row in rows}) == len(rows)
    for row in rows:
        result = difficulty(row["puzzle"])
        assert (result.level, result.score) == (int(row["level"]), int(row["score"]))
        assert pair_bound(row["puzzle"]) == int(row["pair_score"])


def test_record():
    record = max(read(), key=lambda row: int(row["score"]))
    grid = parse(record["puzzle"])
    assert certify_score(grid)[0] == int(record["score"])
    # The puzzle is minimal: without one of its clues, it has several solutions.
    for clue in np.flatnonzero(grid):
        less = grid.copy()
        less[clue] = 0
        assert len(solutions(less, 2)) == 2


def test_loki_degree_two():
    script = runpy.run_path(str(DATA.parent / "scripts" / "check_loki.py"))
    assert script["check"]() == Fraction(59718, 1417)
