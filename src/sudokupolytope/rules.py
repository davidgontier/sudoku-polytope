"""The classical rules, as consequences of the polytope.

Many rules of the players are the same theorem. Fix a row (or a column, or a block) and look
at the 9 x 9 matrix x[cell, digit]: it has nonnegative entries, and all its row sums and
column sums are 1. The same is true if we fix a digit, for the matrix x[row, column]. So we
have 36 bistochastic matrices. If n rows have all their candidates in the same n columns,
then these columns are full, and all the other entries of these columns vanish.

- For a row, a column or a block: naked and hidden singles, pairs, triples...
- For a digit: X-wing, swordfish, jellyfish...
"""

import numpy as np
from numba import njit

from .grid import POPCOUNT, UNITS, parse


def _slices():
    """Return the indices of the candidates in the 36 matrices."""
    cells = np.array([[9 * cell + np.arange(9) for cell in unit] for unit in UNITS])
    digits = np.array([9 * np.arange(81).reshape(9, 9) + k for k in range(9)])
    return np.concatenate([cells, digits])


def _intersections():
    """Return pairs of sets of 6 candidates: if the first one is empty, so is the other."""
    pairs = []
    for block in range(18, 27):
        for line in range(18):
            common = np.intersect1d(UNITS[block], UNITS[line])
            if len(common) == 3:
                b, r = np.setdiff1d(UNITS[block], common), np.setdiff1d(UNITS[line], common)
                pairs += [(9 * s + k, 9 * t + k) for s, t in ((b, r), (r, b)) for k in range(9)]
    return np.array(pairs)


_SLICES = _slices()
_INTERSECTIONS = _intersections()


@njit(cache=True)
def _apply(alive):
    changed = True
    rows = np.zeros(9, dtype=np.int64)
    while changed:
        changed = False
        for matrix in _SLICES:
            for i in range(9):
                rows[i] = 0
                for j in range(9):
                    rows[i] |= alive[matrix[i, j]] << j
            for subset in range(1, 511):
                columns = 0
                for i in range(9):
                    if subset >> i & 1:
                        columns |= rows[i]
                if POPCOUNT[columns] != POPCOUNT[subset]:
                    continue
                for i in range(9):
                    if not subset >> i & 1 and rows[i] & columns:
                        for j in range(9):
                            if columns >> j & 1:
                                alive[matrix[i, j]] = 0
                        rows[i] &= ~columns
                        changed = True
        for pair in _INTERSECTIONS:
            for s in range(2):
                if not alive[pair[s]].any() and alive[pair[1 - s]].any():
                    alive[pair[1 - s]] = 0
                    changed = True


def apply_rules(puzzle):
    """Return the 729 candidates (True or False) which are left by the classical rules."""
    grid = parse(puzzle)
    alive = np.ones((81, 9), dtype=np.int64)
    clues = np.flatnonzero(grid)
    alive[clues] = np.arange(1, 10) == grid[clues, None]
    alive = alive.ravel()
    _apply(alive)
    return alive.astype(bool)
