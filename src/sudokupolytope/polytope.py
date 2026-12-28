"""The polytope of a Sudoku, and the measure of its difficulty.

A candidate is a pair (cell, digit), and its index is 9 * cell + digit - 1. The polytope P
of a puzzle is the set of all x >= 0 in R^729 such that the sum of x is 1

- over the 9 digits of each cell,
- over the 9 places of each digit, in each row, column and block,

and x = 1 for each clue. The solution of the puzzle is a point of P with values 0 and 1.
"""

from typing import NamedTuple

import highspy
import numpy as np

from .grid import CELL_UNITS, parse, solve

TOLERANCE = 1e-6

# CONSTRAINTS[c] contains the 4 equations (out of 324) which contain the candidate c.
_cell, _digit = np.divmod(np.arange(729), 9)
CONSTRAINTS = np.column_stack([_cell, 81 + 9 * CELL_UNITS[_cell] + _digit[:, None]])


class Difficulty(NamedTuple):
    """The difficulty of a puzzle.

    level
        1 if the polytope contains only the solution, 2 if the puzzle is solved after some
        rounds of eliminations, 3 if this method is stuck.
    score
        Number of false candidates which are left at the end (0 for the levels 1 and 2).
    rounds
        Number of rounds.
    first
        Number of false candidates which are left after the first round.
    """

    level: int
    score: int
    rounds: int
    first: int


def solution_candidates(solution):
    """Return the 729 values (0 or 1) of a solution."""
    x = np.zeros(729, dtype=bool)
    x[9 * np.arange(81) + np.asarray(solution) - 1] = True
    return x


def initial_candidates(grid):
    """Return the candidates which are not in conflict with a clue, and the equations left."""
    clues = np.flatnonzero(grid)
    done = np.zeros(324, dtype=bool)
    done[CONSTRAINTS[9 * clues + grid[clues] - 1]] = True
    return ~done[CONSTRAINTS].any(axis=1), ~done


class Polytope:
    """The points of the polytope which vanish outside a set of candidates.

    The clues and their equations are removed. The linear program is solved with the simplex
    method of HiGHS, and each call starts from the previous vertex.
    """

    def __init__(self, alive, equations):
        self.candidates = np.flatnonzero(alive)
        self.size = len(self.candidates)
        number = np.cumsum(equations) - 1
        program = highspy.HighsLp()
        program.num_col_ = self.size
        program.num_row_ = int(equations.sum())
        program.col_cost_ = np.zeros(self.size)
        program.col_lower_ = np.zeros(self.size)
        program.col_upper_ = np.full(self.size, highspy.kHighsInf)
        program.row_lower_ = program.row_upper_ = np.ones(program.num_row_)
        program.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        program.a_matrix_.start_ = np.arange(0, 4 * self.size + 1, 4)
        program.a_matrix_.index_ = number[CONSTRAINTS[self.candidates]].ravel()
        program.a_matrix_.value_ = np.ones(4 * self.size)
        program.sense_ = highspy.ObjSense.kMaximize
        self._solver = highspy.Highs()
        self._solver.setOptionValue("output_flag", False)
        self._solver.setOptionValue("presolve", "off")
        self._solver.setOptionValue("threads", 1)
        self._solver.passModel(program)
        self._columns = np.arange(self.size, dtype=np.int32)

    def maximize(self, cost):
        """Return a vertex which maximizes the sum of cost * x."""
        self._solver.changeColsCost(self.size, self._columns, np.asarray(cost, dtype=float))
        self._solver.run()
        if self._solver.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            raise ArithmeticError("the linear program was not solved")
        return np.array(self._solver.getSolution().col_value)

    def reaches_one(self, false):
        """Tell which false candidates c satisfy max x_c = 1. The others are eliminated."""
        one = np.zeros(self.size, dtype=bool)
        less = ~false
        for c in range(self.size):
            if one[c] or less[c]:
                continue
            # First try: x_c is the priority, and the others which are not known help. A good
            # vertex settles many candidates at once.
            cost = np.where(one | less, 0.0, 1.0)
            cost[c] = 1000
            x = self.maximize(cost)
            one |= x > 1 - TOLERANCE
            if not one[c]:
                x = self.maximize(np.arange(self.size) == c)
                one |= x > 1 - TOLERANCE
                less[c] = not one[c]
        return one & false


def is_reduced(puzzle, solution=None):
    """Tell if the polytope contains only the solution. This is one linear program.

    We maximize the mass outside the solution. The maximum is 0 iff P is a single point.
    """
    grid = parse(puzzle)
    truth = solution_candidates(solve(grid) if solution is None else solution)
    alive, equations = initial_candidates(grid)
    if not alive.any():
        return True
    polytope = Polytope(alive, equations)
    false = ~truth[polytope.candidates]
    return bool(polytope.maximize(false)[false].sum() < TOLERANCE)


def eliminate(puzzle, at_least=0):
    """Remove all the candidates with max x_c < 1, and start again until nothing changes.

    Return the difficulty, and the candidates which are left (False for the clues). If the
    score is smaller than ``at_least``, we may stop before the end and return None: this
    makes a search faster.
    """
    grid = parse(puzzle)
    truth = solution_candidates(solve(grid))
    alive, equations = initial_candidates(grid)
    rounds, first = 0, 0
    while alive.any():
        polytope = Polytope(alive, equations)
        false = ~truth[polytope.candidates]
        if polytope.maximize(false)[false].sum() < TOLERANCE:
            break
        kept = polytope.reaches_one(false)
        rounds += 1
        if rounds == 1:
            first = int(kept.sum())
        if kept.sum() < at_least:
            return None, alive
        if kept.sum() == false.sum():
            return Difficulty(3, int(kept.sum()), rounds, first), alive
        alive[polytope.candidates[false & ~kept]] = False
    if at_least > 0:
        return None, alive
    return Difficulty(1 if rounds == 0 else 2, 0, rounds, first), alive & truth


def difficulty(puzzle):
    """Return the difficulty of a puzzle: level, score, rounds, first."""
    return eliminate(puzzle)[0]
