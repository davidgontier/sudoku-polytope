"""A stronger method, with pairs of candidates.

If no point of P satisfies x_c = x_d = 1, then c and d are not both true, and we can add the
inequality x_c + x_d <= 1 (a cut). It may be new: the polytope only knows that the sum is
smaller than 2. With all these cuts, P is smaller. We eliminate the candidates with
max x_c < 1, and start again until nothing changes.

The pair score is the number of false candidates which are left. It is at most the score.
"""

import highspy
import numpy as np

from .certificate import exact_point
from .grid import parse, solve
from .polytope import (
    CONSTRAINTS,
    TOLERANCE,
    Polytope,
    eliminate,
    initial_candidates,
    solution_candidates,
)

# CONFLICT[c, d] is True if c and d are in the same equation.
_incidence = np.zeros((729, 324), dtype=np.int64)
np.put_along_axis(_incidence, CONSTRAINTS, 1, axis=1)
CONFLICT = _incidence @ _incidence.T > 0


class CutPolytope(Polytope):
    """The polytope with the inequality x_c + x_d <= 1 for each pair in ``cuts``."""

    def __init__(self, alive, equations, cuts):
        super().__init__(alive, equations)
        inside = cuts[np.ix_(self.candidates, self.candidates)]
        self.conflict = inside | CONFLICT[np.ix_(self.candidates, self.candidates)]
        self.cuts = np.argwhere(np.triu(inside))
        number = len(self.cuts)
        if number:
            self._solver.addRows(
                number,
                np.full(number, -highspy.kHighsInf),
                np.ones(number),
                2 * number,
                np.arange(0, 2 * number, 2, dtype=np.int32),
                self.cuts.ravel().astype(np.int32),
                np.ones(2 * number),
            )

    def assume(self, c, true):
        """Add the constraint x_c = 1, or remove it."""
        self._solver.changeColBounds(int(c), float(true), highspy.kHighsInf)

    def points(self, wanted):
        """Yield points of P, such that each wanted candidate with max x_c = 1 is at 1.

        Yield nothing if P is empty.
        """
        wanted = wanted.copy()
        while wanted.any():
            c = np.flatnonzero(wanted)[0]
            wanted[c] = False
            for cost in (wanted + 1000.0 * (np.arange(self.size) == c), None):
                x = self.maximize(np.arange(self.size) == c if cost is None else cost)
                if x is None:
                    return
                wanted &= x < 1 - TOLERANCE
                yield x
                if x[c] > 1 - TOLERANCE:
                    break

    def maximize(self, cost):
        """Return a vertex which maximizes the sum of cost * x, or None if P is empty."""
        try:
            return super().maximize(cost)
        except ArithmeticError:
            if self._solver.getModelStatus() == highspy.HighsModelStatus.kInfeasible:
                return None
            raise


def _new_cuts(polytope, check=None):
    """Return the pairs (c, d) such that no point satisfies x_c = x_d = 1.

    ``check`` is called on all the points that we use to show that a pair is possible.
    """
    possible = np.zeros((polytope.size, polytope.size), dtype=bool)
    for c in range(polytope.size):
        polytope.assume(c, True)
        for x in polytope.points(~polytope.conflict[c] & ~possible[c]):
            if check is not None:
                check(x)
            one = np.flatnonzero(x > 1 - TOLERANCE)
            possible[np.ix_(one, one)] = True
        polytope.assume(c, False)
    # The diagonal tells if c itself is possible.
    return ~possible & ~polytope.conflict | np.diag(~possible.diagonal())


def eliminate_pairs(puzzle):
    """Return the candidates which are left with this method, and the cuts."""
    grid = parse(puzzle)
    truth = solution_candidates(solve(grid))
    result, alive = eliminate(grid)
    equations = initial_candidates(grid)[1]
    cuts = np.zeros((729, 729), dtype=bool)
    if result.level < 3:
        return alive, cuts
    while True:
        polytope = CutPolytope(alive, equations, cuts)
        new = _new_cuts(polytope)
        if not new.any():
            return alive, cuts
        alive[polytope.candidates[new.diagonal()]] = False
        cuts[np.ix_(polytope.candidates, polytope.candidates)] |= new
        np.fill_diagonal(cuts, False)
        while True:
            polytope = CutPolytope(alive, equations, cuts)
            false = ~truth[polytope.candidates]
            if polytope.maximize(false)[false].sum() < TOLERANCE:
                return alive & truth, cuts
            kept = np.zeros(polytope.size, dtype=bool)
            for x in polytope.points(false):
                kept |= x > 1 - TOLERANCE
            if (kept | ~false).all():
                break
            alive[polytope.candidates[false & ~kept]] = False


def pair_score(puzzle):
    """Return the number of false candidates which are left when we use pairs."""
    grid = parse(puzzle)
    alive = eliminate_pairs(grid)[0]
    return int((alive & ~solution_candidates(solve(grid))).sum())


def certify_pair_score(puzzle):
    """Return a proved lower bound for the pair score.

    For each pair without a cut, we find a rational point with x_c = x_d = 1 which satisfies
    exactly all the equations and all the cuts. By induction, the method never adds another
    cut, and never eliminates another candidate.
    """
    grid = parse(puzzle)
    truth = solution_candidates(solve(grid))
    alive, cuts = eliminate_pairs(grid)
    if not (alive & ~truth).any():
        return 0
    equations = initial_candidates(grid)[1]
    polytope = CutPolytope(alive, equations, cuts)

    def check(x):
        point = exact_point(x, polytope.candidates, equations)
        if point is None:
            raise ArithmeticError("this point is not exact")
        integers, common = point
        a, b = polytope.cuts.T
        one = x > 1 - TOLERANCE
        if (integers[a] + integers[b] > common).any() or (integers[one] != common).any():
            raise ArithmeticError("this point is not exact")

    if _new_cuts(polytope, check).any():
        raise ArithmeticError("the method is not finished")
    return int((alive & ~truth).sum())
