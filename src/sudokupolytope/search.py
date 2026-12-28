"""Search for the hardest puzzles.

If we add a clue to a puzzle, then P is smaller, so the score is smaller or equal. So the
hardest puzzles are among the minimal ones (all the clues are needed). We start from a hard
puzzle, remove two clues, and add at most two other ones, in all the possible ways.
"""

import numpy as np
from numba import njit

from .canonical import canonical_form
from .forcing import forcing_candidates, singles
from .grid import POPCOUNT, parse, solutions, to_string


@njit(cache=True)
def _count_pairs(found, empty):
    """Count the solutions which contain a candidate, and a pair of candidates."""
    one = np.zeros(729, dtype=np.int64)
    two = np.zeros((729, 729), dtype=np.int32)
    index = np.zeros(len(empty), dtype=np.int64)
    for solution in found:
        for i, cell in enumerate(empty):
            index[i] = 9 * cell + solution[cell] - 1
            one[index[i]] += 1
        for i in range(len(empty)):
            row = two[index[i]]
            for j in range(i + 1, len(empty)):
                row[index[j]] += 1
    return one, two


@njit(cache=True)
def _is_hard(grid, at_least):
    if POPCOUNT[singles(grid)].sum() - 81 < at_least:
        return False
    return POPCOUNT[forcing_candidates(grid, at_least)].sum() - 81 >= at_least


@njit(cache=True)
def neighbors(grid, at_least, limit):
    """Return the hard puzzles that we get if we replace two clues by at most two others.

    A puzzle is hard if its forcing bound is not smaller than ``at_least``. When we remove
    two clues and get more than ``limit`` solutions, we skip this case.
    """
    hard = [grid.copy()]
    clues = np.flatnonzero(grid)
    for a in range(len(clues)):
        for b in range(a + 1, len(clues)):
            h = grid.copy()
            h[clues[a]] = 0
            h[clues[b]] = 0
            found = solutions(h, limit)
            if len(found) == limit:
                continue
            if len(found) == 1:
                if _is_hard(h, at_least):
                    hard.append(h)
                continue
            empty = np.flatnonzero(h == 0)
            one, two = _count_pairs(found, empty)
            for i, first in enumerate(empty):
                for d in range(9):
                    n = 9 * first + d
                    if one[n] == 0:
                        continue
                    h[first] = d + 1
                    if one[n] == 1:
                        if _is_hard(h, at_least):
                            hard.append(h.copy())
                    else:
                        for second in empty[i + 1 :]:
                            for e in range(9):
                                m = 9 * second + e
                                if two[n, m] == 1 and one[m] > 1:
                                    h[second] = e + 1
                                    if _is_hard(h, at_least):
                                        hard.append(h.copy())
                                    h[second] = 0
                    h[first] = 0
    return hard[1:]


def bound(grid):
    """Return the forcing bound of a grid."""
    return int(POPCOUNT[forcing_candidates(grid, 0)].sum()) - 81


def expand(job):
    """Return {canonical form: forcing bound} for the hard neighbors of a puzzle."""
    puzzle, at_least, limit = job
    return {
        to_string(canonical_form(h)): bound(h)
        for h in neighbors(parse(puzzle), at_least, limit)
    }


def choose(pool, done, rng, width=2.5):
    """Choose the next puzzle: a hard one, which was not expanded before, and some noise."""
    keys = [k for k in pool if k not in done]
    noisy = np.array([pool[k] for k in keys]) + width * rng.gumbel(size=len(keys))
    return keys[int(np.argmax(noisy))]
