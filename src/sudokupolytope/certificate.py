"""An exact proof that a score is at least s.

The linear programs are solved with floating point numbers. Here we do not trust them: we
round their solutions to rational numbers, and we check everything with integers.

Let L be a set of candidates, and assume that for each false candidate c in L, there is a
point x of P which vanishes outside L, and such that x_c = 1. Then no candidate of L is ever
eliminated (by induction on the eliminations), so the score is at least the number of false
candidates in L.
"""

from fractions import Fraction
from math import lcm

import numpy as np

from .grid import parse, solve
from .polytope import (
    CONSTRAINTS,
    TOLERANCE,
    Polytope,
    eliminate,
    initial_candidates,
    solution_candidates,
)


def exact_point(x, candidates, equations, largest=10_000):
    """Return (integers n, d) with x = n / d if this is exactly a point of P, or None."""
    values = [Fraction(float(v)).limit_denominator(largest) for v in x]
    common = lcm(*(v.denominator for v in values))
    if common > 10**12:
        return None
    integers = np.array([int(v * common) for v in values], dtype=np.int64)
    if integers.min() < 0:
        return None
    sums = np.zeros(324, dtype=np.int64)
    np.add.at(sums, CONSTRAINTS[candidates].ravel(), np.repeat(integers, 4))
    return (integers, common) if (sums[equations] == common).all() else None


def certify_score(puzzle):
    """Return a proved lower bound for the score, and the largest denominator we used."""
    grid = parse(puzzle)
    truth = solution_candidates(solve(grid))
    result, alive = eliminate(grid)
    if result.level < 3:
        return 0, 1
    equations = initial_candidates(grid)[1]
    polytope = Polytope(alive, equations)
    false = ~truth[polytope.candidates]
    proved = np.zeros(polytope.size, dtype=bool)
    largest = 1
    for c in np.flatnonzero(false):
        if proved[c]:
            continue
        cost = np.where(proved | ~false, 0.0, 1.0)
        for objective in (np.where(np.arange(polytope.size) == c, 1000.0, cost), None):
            if objective is None:
                objective = np.arange(polytope.size) == c
            x = polytope.maximize(objective)
            point = exact_point(x, polytope.candidates, equations)
            if point is not None and x[c] > 1 - TOLERANCE:
                integers, common = point
                proved |= integers == common
                largest = max(largest, common)
                break
        if not proved[c]:
            raise ArithmeticError("no exact point found for a candidate")
    return int((proved & false).sum()), largest
