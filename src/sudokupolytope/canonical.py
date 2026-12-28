"""The symmetries of the Sudoku, and a canonical form.

We can permute the digits, the rows in a band, the bands, the same for the columns, and
transpose the grid. This is a group of order 2 * 6^8 * 9! = 1 218 998 108 160.
"""

from itertools import permutations, product

import numpy as np
from numba import njit

from .grid import parse, solve

_ORDERS = list(permutations(range(3)))
# The 1296 permutations of the columns which preserve the blocks.
_COLUMNS = np.array(
    [
        [3 * band[k // 3] + inside[k // 3][k % 3] for k in range(9)]
        for band in _ORDERS
        for inside in product(_ORDERS, repeat=3)
    ]
)


@njit(cache=True)
def _sort3(values):
    """Return the order of three distinct values."""
    a, b, c = 0, 1, 2
    if values[a] > values[b]:
        a, b = b, a
    if values[b] > values[c]:
        b, c = c, b
        if values[a] > values[b]:
            a, b = b, a
    return a, b, c


@njit(cache=True)
def _smallest(solution, clues):
    """Return the smallest image of the solution, and the corresponding clues."""
    best = np.full(81, 10)
    best_clues = np.full(81, 10)
    image = np.zeros(81, dtype=np.int64)
    image_clues = np.zeros(81, dtype=np.int64)
    label = np.zeros(10, dtype=np.int64)
    rows = np.zeros(9, dtype=np.int64)
    smallest = np.zeros(3, dtype=np.int64)
    for transpose in range(2):
        s = solution.reshape(9, 9).T if transpose else solution.reshape(9, 9)
        p = clues.reshape(9, 9).T if transpose else clues.reshape(9, 9)
        for top in range(9):
            for columns in _COLUMNS:
                # The first row becomes 123456789, so the new digits are known.
                for k in range(9):
                    label[s[top, columns[k]]] = k + 1
                # The first column has distinct digits: it gives the order of the rows.
                for b in range(3):
                    values = (
                        label[s[3 * b, columns[0]]],
                        label[s[3 * b + 1, columns[0]]],
                        label[s[3 * b + 2, columns[0]]],
                    )
                    order = _sort3(values)
                    smallest[b] = values[order[0]]
                    for i in range(3):
                        rows[3 * b + i] = 3 * b + order[i]
                bands = _sort3((smallest[0], smallest[1], smallest[2]))
                state = 0
                for i in range(9):
                    row = rows[3 * bands[i // 3] + i % 3]
                    for k in range(9):
                        n = 9 * i + k
                        image[n] = label[s[row, columns[k]]]
                        image_clues[n] = label[p[row, columns[k]]]
                        if state == 0 and image[n] != best[n]:
                            state = -1 if image[n] < best[n] else 1
                    if state == 1:
                        break
                if state == 0:
                    for n in range(81):
                        if image_clues[n] != best_clues[n]:
                            state = -1 if image_clues[n] < best_clues[n] else 1
                            break
                if state == -1:
                    best[:] = image
                    best_clues[:] = image_clues
    return best_clues


def canonical_form(puzzle):
    """Return the canonical form of a puzzle with a unique solution.

    Two puzzles are equivalent iff they have the same canonical form. We look for the image
    of the solution which is the smallest one (in the lexicographic order). It starts with
    123456789, so we only have to choose the transposition (2), the first row (9) and the
    order of the columns (1296): the digits and the other rows follow. If several images are
    equal (the solution has symmetries), we take the one with the smallest clues.
    """
    grid = parse(puzzle)
    return _smallest(solve(grid), grid)


def shuffle(puzzle, rng):
    """Apply a random symmetry to a puzzle."""

    def order():
        return np.concatenate([3 * b + rng.permutation(3) for b in rng.permutation(3)])

    grid = parse(puzzle).reshape(9, 9)[order()][:, order()]
    if rng.random() < 0.5:
        grid = grid.T
    return np.concatenate([[0], 1 + rng.permutation(9)])[grid].ravel()
