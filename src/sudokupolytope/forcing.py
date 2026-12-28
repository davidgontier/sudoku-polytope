"""A fast upper bound for the score.

We use only two rules (the singles): a cell with only one candidate, and a digit with only
one place in a unit. Then we assume that a candidate c is true, and apply these rules. If
there is a contradiction, c is eliminated.

This is weaker than the polytope. The rules are linear consequences of the equations, so if
there is a contradiction, no point of P satisfies x_c = 1, and max x_c < 1. Hence a candidate
which is eliminated here is also eliminated by the polytope, and

    score <= forcing_bound.

This takes less than 1 ms, instead of several hundred linear programs.

We do the same with pairs of candidates. If we assume that c and d are true, and get a
contradiction, then we add the cut "c and d are not both true", and use it in the next steps.
In the same way, pair score <= pair_bound. This takes about 0.1 s, instead of 1 minute.
"""

import numpy as np
from numba import njit

from .grid import CELL_UNITS, POPCOUNT, UNITS, parse

# The 20 cells which share a unit with a cell.
_PEERS = np.array(
    [
        [d for d in range(81) if d != c and (CELL_UNITS[c] == CELL_UNITS[d]).any()]
        for c in range(81)
    ]
)


@njit(cache=True)
def _propagate(left, stack, size):
    """Apply the singles. ``stack`` contains cells which have just one candidate left.

    Return False if there is a contradiction.
    """
    while True:
        while size:
            size -= 1
            digit = left[stack[size]]
            for cell in _PEERS[stack[size]]:
                if left[cell] & digit:
                    left[cell] &= ~digit
                    if left[cell] == 0:
                        return False
                    if POPCOUNT[left[cell]] == 1:
                        stack[size] = cell
                        size += 1
        for u in range(27):
            once, twice = 0, 0
            for cell in UNITS[u]:
                twice |= once & left[cell]
                once |= left[cell]
            if once != 511:
                return False
            single = once & ~twice
            for cell in UNITS[u]:
                digit = left[cell] & single
                if POPCOUNT[digit] > 1:
                    return False
                if digit and left[cell] != digit:
                    left[cell] = digit
                    stack[size] = cell
                    size += 1
            if size:
                break
        if size == 0:
            return True


@njit(cache=True)
def singles(grid):
    """Return the candidates (a set for each cell) which are left by the singles."""
    left = np.full(81, 511)
    stack = np.zeros(243, dtype=np.int64)
    clues = np.flatnonzero(grid)
    for n, cell in enumerate(clues):
        left[cell] = 1 << (grid[cell] - 1)
        stack[n] = cell
    if not _propagate(left, stack, len(clues)):
        left[:] = 0
    return left


@njit(cache=True)
def forcing_candidates(grid, at_least):
    """Return the candidates which are left when no more assumption gives a contradiction.

    We stop as soon as there are less than ``at_least`` false candidates.
    """
    left = singles(grid)
    trial = np.zeros(81, dtype=np.int64)
    stack = np.zeros(243, dtype=np.int64)
    changed = left[0] > 0
    while changed and POPCOUNT[left].sum() - 81 >= at_least:
        changed = False
        for cell in range(81):
            for k in range(9):
                digit = 1 << k
                if not left[cell] & digit or left[cell] == digit:
                    continue
                trial[:] = left
                trial[cell] = digit
                stack[0] = cell
                if not _propagate(trial, stack, 1):
                    left[cell] &= ~digit
                    changed = True
                    stack[0] = cell
                    _propagate(left, stack, int(POPCOUNT[left[cell]] == 1))
    return left


def forcing_bound(puzzle):
    """Return an upper bound for the score of a puzzle with a unique solution."""
    return int(POPCOUNT[forcing_candidates(parse(puzzle), 0)].sum()) - 81


@njit(cache=True)
def _propagate_cuts(left, stack, size, cuts, used):
    """Apply the singles and the cuts. Return False if there is a contradiction.

    ``cuts[c]`` contains, for each cell, the candidates which are not compatible with c, and
    ``used`` tells which cells are solved, with their cuts already applied.
    """
    if not _propagate(left, stack, size):
        return False
    changed = True
    while changed:
        changed, size = False, 0
        for cell in range(81):
            if used[cell] or POPCOUNT[left[cell]] > 1:
                continue
            used[cell] = True
            cut = cuts[9 * cell + POPCOUNT[left[cell] - 1]]
            for other in range(81):
                if left[other] & cut[other]:
                    left[other] &= ~cut[other]
                    changed = True
                    if left[other] == 0:
                        return False
                    if POPCOUNT[left[other]] == 1:
                        stack[size] = other
                        size += 1
        if changed and not _propagate(left, stack, size):
            return False
    return True


@njit(cache=True)
def pair_candidates(grid, at_least):
    """Return the candidates which are left when we use pairs.

    We stop as soon as there are less than ``at_least`` false candidates.
    """
    left = forcing_candidates(grid, at_least)
    cuts = np.zeros((729, 81), dtype=np.int64)
    stack = np.zeros(243, dtype=np.int64)
    changed = True
    while changed and POPCOUNT[left].sum() - 81 >= max(at_least, 1):
        changed = False
        for cell in range(81):
            for k in range(9):
                digit = 1 << k
                if not left[cell] & digit or left[cell] == digit:
                    continue
                first = left.copy()
                first[cell] = digit
                stack[0] = cell
                used = POPCOUNT[left] == 1
                possible = _propagate_cuts(first, stack, 1, cuts, used)
                for n in range(729):
                    other, other_digit = n // 9, 1 << (n % 9)
                    if not possible:
                        break
                    if not first[other] & other_digit or first[other] == other_digit:
                        continue
                    second = first.copy()
                    second[other] = other_digit
                    stack[0] = other
                    if not _propagate_cuts(second, stack, 1, cuts, used.copy()):
                        cuts[9 * cell + k, other] |= other_digit
                        cuts[n, cell] |= digit
                        changed = True
                        first[other] &= ~other_digit
                        stack[0] = other
                        size = int(POPCOUNT[first[other]] == 1)
                        possible = _propagate_cuts(first, stack, size, cuts, used)
                if not possible:
                    left[cell] &= ~digit
                    changed = True
                    stack[0] = cell
                    _propagate(left, stack, int(POPCOUNT[left[cell]] == 1))
    return left


def pair_bound(puzzle):
    """Return an upper bound for the pair score of a puzzle with a unique solution."""
    return int(POPCOUNT[pair_candidates(parse(puzzle), 0)].sum()) - 81
