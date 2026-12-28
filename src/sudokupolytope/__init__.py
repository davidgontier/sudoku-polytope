"""Measure the difficulty of a Sudoku with a polytope."""

from .canonical import canonical_form, shuffle
from .certificate import certify_score
from .forcing import forcing_bound, pair_bound
from .grid import parse, solve, to_string
from .pairs import certify_pair_score, pair_score
from .polytope import Difficulty, Polytope, difficulty, is_reduced

__version__ = "1.0.0"

__all__ = [
    "Difficulty",
    "Polytope",
    "canonical_form",
    "certify_pair_score",
    "certify_score",
    "difficulty",
    "forcing_bound",
    "is_reduced",
    "pair_bound",
    "pair_score",
    "parse",
    "shuffle",
    "solve",
    "to_string",
]
