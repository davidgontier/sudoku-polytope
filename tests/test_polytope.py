from itertools import product

import numpy as np
import pytest

from sudokupolytope import (
    certify_score,
    difficulty,
    forcing_bound,
    is_reduced,
    parse,
    shuffle,
    solve,
)
from sudokupolytope.polytope import CONSTRAINTS, solution_candidates
from sudokupolytope.rules import apply_rules

EVEREST = "8..........36......7..9.2...5...7.......457.....1...3...1....68..85...1..9....4.."
EASY = ".23..9.819172.8.6.58..1.7..89......67356812..1..9..837..9.2...8.781.49..25189.6.."


def test_constraints():
    # Each equation contains 9 candidates, and a solution satisfies all of them.
    assert (np.bincount(CONSTRAINTS.ravel(), minlength=324) == 9).all()
    solution = solve(
        "8..........36......7..9.2...5...7.......457.....1...3...1....68..85...1..9....4.."
    )
    used = CONSTRAINTS[solution_candidates(solution)]
    assert (np.bincount(used.ravel(), minlength=324) == 1).all()
    for a, b in product((0, 100, 728), (5, 300)):
        ca, da, cb, db = a // 9, a % 9, b // 9, b % 9
        conflict = ca == cb or (
            da == db
            and (
                ca // 9 == cb // 9
                or ca % 9 == cb % 9
                or (ca // 27, ca % 9 // 3) == (cb // 27, cb % 9 // 3)
            )
        )
        assert bool(set(CONSTRAINTS[a]) & set(CONSTRAINTS[b])) == conflict


def test_difficulty(example):
    puzzle, level, score = example
    result = difficulty(puzzle)
    assert (result.level, result.score) == (level, score)
    assert is_reduced(puzzle) == (level == 1)
    assert forcing_bound(puzzle) >= score
    assert certify_score(puzzle)[0] == score


def test_symmetry(example):
    result = difficulty(example[0])
    assert difficulty(shuffle(example[0], np.random.default_rng(1))) == result


def test_more_clues_are_easier(golden):
    grid = parse(golden)
    solution = solve(grid)
    for cell in np.flatnonzero(grid == 0)[::12]:
        easier = grid.copy()
        easier[cell] = solution[cell]
        assert difficulty(easier).score <= 180


@pytest.mark.parametrize("seed", range(5))
def test_rules_are_consequences_of_the_polytope(seed):
    # Remove random clues from a full grid. The rules never remove a true candidate, and if
    # they solve the puzzle, then the polytope is reduced.
    rng = np.random.default_rng(seed)
    grid = solve(
        ".23..9.819172.8.6.58..1.7..89......67356812..1..9..837..9.2...8.781.49..25189.6.."
    )
    solution = grid.copy()
    for cell in rng.permutation(81):
        easier = grid.copy()
        easier[cell] = 0
        if apply_rules(easier).sum() == 81:
            grid = easier
    left = apply_rules(grid)
    assert left[solution_candidates(solution)].all()
    assert (grid > 0).sum() < 40
    assert is_reduced(grid)
