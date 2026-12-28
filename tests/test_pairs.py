import numpy as np

from sudokupolytope import (
    certify_pair_score,
    difficulty,
    pair_bound,
    pair_score,
    parse,
    shuffle,
    solve,
)
from sudokupolytope.pairs import CONFLICT, eliminate_pairs
from sudokupolytope.polytope import solution_candidates

# Loki, by mith, and five more clues which are found by the method.
LOKI = "57....9..........8.1...9.....168..42...1.28.9..2.9416.....26....6.9.82.4.2.41.6.."


def test_conflict():
    # Each candidate is in conflict with 8 digits in its cell, and 20 cells.
    assert (CONFLICT.sum(axis=1) == 1 + 8 + 20).all()


def test_loki():
    # The lower bound and the upper bound are equal, so the pair score is 91.
    assert certify_pair_score(LOKI) == pair_bound(LOKI) == 91
    rng = np.random.default_rng(0)
    assert {pair_bound(shuffle(LOKI, rng)) for _ in range(5)} == {91}


def test_cuts_are_true(golden):
    # We add some clues, to make it faster.
    solution = solve(golden)
    truth = solution_candidates(solution)
    grid = parse(golden)
    for cell in np.flatnonzero(grid == 0):
        easier = grid.copy()
        easier[cell] = solution[cell]
        if difficulty(easier).level == 3:
            break
    alive, cuts = eliminate_pairs(easier)
    assert alive[truth].sum() + (easier > 0).sum() == 81
    assert cuts.any() and not cuts[np.ix_(truth, truth)].any()


def test_easy_puzzle(example):
    if example[1] < 3:
        assert pair_score(example[0]) == 0
