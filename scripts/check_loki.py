"""Check, with integers only, that Loki is not solved by the degree 2 of Sherali and Adams.

The unknowns are x_c for each candidate c, and y_cd = y_dc for each pair. The constraints are

- x is in the polytope P of the puzzle,
- y_cc = x_c, y_cd >= 0, and y_cd = 0 if c and d are in the same equation,
- for each c and each equation, the sum of y_cd over the candidates d of the equation is x_c.

The solution of the puzzle satisfies them, with y_cd = x_c x_d. We check that the point of the
file data/loki_degree_two.npz satisfies them too, and that it is not the solution.
"""

from fractions import Fraction
from pathlib import Path

import numpy as np

from sudokupolytope import parse, solve
from sudokupolytope.pairs import CONFLICT
from sudokupolytope.polytope import CONSTRAINTS, solution_candidates

DATA = Path(__file__).parents[1] / "data"
LOKI = "57....9..........8.1.........168..4......28.9..2.9416.....2.....6.9.82.4...41.6.."


def check():
    """Return the weight of the false candidates."""
    with np.load(DATA / "loki_degree_two.npz") as file:
        one = int(file["denominator"])
        support = file["support"].astype(int)
        y = np.zeros((729, 729), dtype=np.int64)
        y[np.ix_(support, support)] = file["pairs"]
    x = y.diagonal()
    puzzle = parse(LOKI)
    clues = np.flatnonzero(puzzle)
    assert (y >= 0).all() and (y == y.T).all()
    assert (y[CONFLICT & ~np.eye(729, dtype=bool)] == 0).all()
    assert (x[9 * clues + puzzle[clues] - 1] == one).all()
    for equation in range(324):
        members = (CONSTRAINTS == equation).any(axis=1)
        assert members.sum() == 9
        assert x[members].sum() == one
        assert (y[:, members].sum(axis=1) == x).all()
    return Fraction(int(x[~solution_candidates(solve(puzzle))].sum()), one)


if __name__ == "__main__":
    weight = check()
    assert weight > 0
    print(f"All the equations are satisfied, and the false candidates have weight {weight}.")
    print("So the degree 2 of Sherali and Adams does not solve Loki.")
