"""Sudoku grids, and a fast solver.

A grid is an array of 81 integers, read line by line. The value 0 is an empty cell.
A set of candidates in a cell is an integer between 0 and 511: the bit k is the digit k + 1.
"""

import numpy as np
from numba import njit

CELL_ROW = np.arange(81) // 9
CELL_COLUMN = np.arange(81) % 9
CELL_BLOCK = 3 * (CELL_ROW // 3) + CELL_COLUMN // 3

# UNITS[u] contains the 9 cells of a unit: 9 rows, then 9 columns, then 9 blocks.
UNITS = np.array(
    [
        np.flatnonzero(index == u)
        for index in (CELL_ROW, CELL_COLUMN, CELL_BLOCK)
        for u in range(9)
    ]
)
# CELL_UNITS[c] contains the 3 units of the cell c.
CELL_UNITS = np.stack([CELL_ROW, 9 + CELL_COLUMN, 18 + CELL_BLOCK], axis=1)

POPCOUNT = np.array([bin(m).count("1") for m in range(512)])


def parse(puzzle):
    """Read a grid from a string of 81 characters (0 or . for an empty cell) or an array."""
    if not isinstance(puzzle, str):
        grid = np.array(puzzle, dtype=np.int64).ravel()
    else:
        text = "".join(puzzle.split()).replace(".", "0")
        if not (text.isascii() and text.isdigit()):
            raise ValueError("a grid contains only digits and dots")
        grid = np.array([int(c) for c in text], dtype=np.int64)
    if grid.shape != (81,) or grid.min() < 0 or grid.max() > 9:
        raise ValueError("a grid has 81 cells, with values between 0 and 9")
    return grid


def to_string(grid):
    """Write a grid as a string of 81 characters, with dots for the empty cells."""
    return "".join(str(d) if d else "." for d in np.asarray(grid).ravel())


@njit(cache=True)
def _possible(used, cell):
    row, column, block = CELL_UNITS[cell]
    return 511 & ~(used[row] | used[column] | used[block])


@njit(cache=True)
def _choose(grid, used):
    """Return the most constrained cell and its candidates (-1 if the grid is full)."""
    best, fewest, candidates = -1, 10, 0
    for cell in range(81):
        if grid[cell] == 0:
            possible = _possible(used, cell)
            if POPCOUNT[possible] < fewest:
                best, fewest, candidates = cell, POPCOUNT[possible], possible
                if fewest < 2:
                    return best, candidates
    if best < 0:
        return best, candidates
    # Every cell has several candidates: look for a digit with only one place in a unit.
    for u in range(27):
        once, twice, placed = 0, 0, 0
        for cell in UNITS[u]:
            if grid[cell] == 0:
                possible = _possible(used, cell)
                twice |= once & possible
                once |= possible
            else:
                placed |= 1 << (grid[cell] - 1)
        if once | placed != 511:
            return best, 0
        single = once & ~twice
        if single:
            digit = single & -single
            for cell in UNITS[u]:
                if grid[cell] == 0 and _possible(used, cell) & digit:
                    return cell, digit
    return best, candidates


@njit(cache=True)
def solutions(grid, limit):
    """Return an array with the solutions of the grid (at most ``limit`` of them)."""
    grid = grid.copy()
    found = np.zeros((min(limit, 16), 81), dtype=np.uint8)
    count = 0
    used = np.zeros(27, dtype=np.int64)
    for cell in range(81):
        if grid[cell]:
            bit = 1 << (grid[cell] - 1)
            for u in CELL_UNITS[cell]:
                if used[u] & bit:
                    return found[:0]
                used[u] |= bit
    cells = np.zeros(82, dtype=np.int64)
    choices = np.zeros(82, dtype=np.int64)
    depth = 0
    cells[0], choices[0] = _choose(grid, used)
    if cells[0] < 0:
        found[0] = grid
        return found[:1]
    while depth >= 0:
        cell = cells[depth]
        if grid[cell]:
            bit = 1 << (grid[cell] - 1)
            for u in CELL_UNITS[cell]:
                used[u] &= ~bit
            grid[cell] = 0
        if choices[depth] == 0:
            depth -= 1
            continue
        bit = choices[depth] & -choices[depth]
        choices[depth] &= ~bit
        grid[cell] = POPCOUNT[bit - 1] + 1
        for u in CELL_UNITS[cell]:
            used[u] |= bit
        following, candidates = _choose(grid, used)
        if following < 0:
            if count == len(found):
                larger = np.zeros((min(limit, 4 * count), 81), dtype=np.uint8)
                larger[:count] = found
                found = larger
            found[count] = grid
            count += 1
            if count == limit:
                return found
        else:
            depth += 1
            cells[depth], choices[depth] = following, candidates
    return found[:count]


def solve(puzzle):
    """Return the solution of a puzzle. Raise an error if it is not unique."""
    found = solutions(parse(puzzle), 2)
    if len(found) != 1:
        raise ValueError("no solution" if len(found) == 0 else "several solutions")
    return found[0].astype(np.int64)
