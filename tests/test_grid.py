import numpy as np
import pytest

from sudokupolytope import canonical_form, parse, shuffle, solve, to_string
from sudokupolytope.grid import UNITS, solutions


def test_solution(example):
    puzzle = parse(example[0])
    solution = solve(puzzle)
    assert (np.sort(solution[UNITS], axis=1) == np.arange(1, 10)).all()
    assert (solution[puzzle > 0] == puzzle[puzzle > 0]).all()


def test_number_of_solutions():
    found = solutions(parse("." * 81), 1000)
    assert len(np.unique(found, axis=0)) == 1000
    full = "123456789456789123789123456231674895875912364694538217317265948542897631968341572"
    assert len(solutions(parse(full), 10)) == 1
    # The digits 1 and 2 are twice in the first block.
    assert len(solutions(parse("12" + "." * 7 + "21" + "." * 70), 10)) == 0


def test_errors(golden):
    with pytest.raises(ValueError, match="several"):
        solve(golden.replace("3", "."))
    with pytest.raises(ValueError, match="no solution"):
        solve("11" + "." * 79)
    with pytest.raises(ValueError, match="81"):
        parse("123")


def test_canonical_form(example, golden):
    rng = np.random.default_rng(0)
    form = to_string(canonical_form(example[0]))
    assert to_string(canonical_form(form)) == form
    for _ in range(20):
        assert to_string(canonical_form(shuffle(example[0], rng))) == form
    if example[0] != golden:
        assert to_string(canonical_form(golden)) != form
