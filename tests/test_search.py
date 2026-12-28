import numpy as np

from sudokupolytope import (
    canonical_form,
    difficulty,
    forcing_bound,
    parse,
    shuffle,
    solve,
    to_string,
)
from sudokupolytope.search import choose, expand, neighbors


def test_neighbors(golden):
    grid = parse(golden)
    found = neighbors(grid, 150, 2000)
    assert len(found) > 0
    for h in found[:5]:
        solve(h)  # the solution is unique
        assert ((h != grid) & (grid > 0)).sum() <= 2
        assert ((h != grid) & (h > 0)).sum() <= 2
        assert 150 <= forcing_bound(h)
        assert difficulty(h).score <= forcing_bound(h)


def test_expand_and_choose(golden):
    pool = expand((golden, 150, 2000))
    assert all(forcing_bound(p) == score for p, score in pool.items())
    assert all(to_string(canonical_form(p)) == p for p in pool)
    done = set(list(pool)[1:])
    assert choose(pool, done, np.random.default_rng(0)) == next(iter(pool))


def test_bound_is_invariant(golden):
    rng = np.random.default_rng(0)
    for h in neighbors(parse(golden), 100, 2000):
        assert len({forcing_bound(shuffle(h, rng)) for _ in range(5)}) == 1
