# Sudoku polytope

[![tests](https://github.com/davidgontier/sudoku-polytope/actions/workflows/tests.yml/badge.svg)](https://github.com/davidgontier/sudoku-polytope/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

How hard is a Sudoku? Here is an answer with linear programming, and a very hard puzzle:

![The hardest puzzle](figures/fig3_hardest.png)

*Left: the puzzle. Right: the candidates which are left when our method is stuck. The false ones are in blue. There are 207 of them, a record for this measure. We call this puzzle **Funny Bone**: the human body has 206 bones, and this is the 207th.*

David Gontier wrote the initial code in 2014. It was entirely rewritten by Claude Opus 5.6 in 2026, which also added the score and the search.

## The main idea

A **candidate** $c = (i, j, k)$ is the sentence "there is a $k$ in the cell $(i, j)$". A solution is a vector $x$ of size $9^3 = 729$ with values $0$ or $1$, with $x_c = 1$ if $c$ is true. The rules of the Sudoku are $4 \times 81 = 324$ linear equations: the sum of $x$ is $1$ in each cell (81 cells, so 81 equations), and the sum of $x$ is $1$ for each digit in each row, each column and each block.

We then add the clues of a given Sudoku, by setting $x_c = 1$ for each given clue $c$. We end up with a problem of the form: find $x$ **integer valued** which solves $A x = \mathbf{1}$, where $A$ is a matrix of size $(324 + C) \times 729$ ($C$ is the number of initial clues), and $\mathbf{1}$ is a column vector of size $(324 + C)$ where each entry is $1$.

Finding an **integer valued** solution is a difficult problem (NP-hard for grids of arbitrary size; here, the size is 9). One can *relax* the condition that $x$ has values $0$ or $1$, and look for a solution with $x \ge 0$ (or, equivalently, $x \in [0, 1]^{729}$). The set of solutions to

$$ A x = \mathbf{1}, \quad x \in [0, 1]^{729}, $$

is a polytope $P$, which contains the solution of the Sudoku.

In 2011, for my Master thesis, I proved the following theorem (see also Provan [1]).

**Theorem.** *If a Sudoku can be solved with the following rules: unique candidate, unique position, naked and hidden pairs, triples, etc., X-wing, swordfish, etc., then $P$ contains a unique point (which is the solution).*

The contrapositive is more interesting: if $P$ is not a single point, then one needs other rules to solve the Sudoku, for instance an XY-wing. This is the case for about 50% of the random Sudokus that we tested.

## The number of *false candidates* of a Sudoku

In 2026, I asked Claude Opus 5.6 to investigate this problem further. For each candidate $c$ (there are 729 of them), one can compute

$$ m_c = \max_{x \in P} x_c. $$

If $m_c < 1$, then $c$ is false, hence $x_c = 0$. We can therefore add the constraint $x_c = 0$, and the new polytope $P$ is smaller. Then we start again. This suggests to introduce three **levels** of difficulties:

1. $P$ is a singleton, which contains only the solution. One linear program is enough to see it.
2. The puzzle is solved after some eliminations ($m_c < 1$ for some $c$).
3. The method is stuck: there are false candidates left, and all of them satisfy $m_c = 1$.

The **score** is the number of false candidates which are left at the end. It does not depend on the order of the eliminations, and it is the same if we permute the digits, the rows, etc.

![Levels](figures/fig1_levels.png)

*Samples of public lists (1000 puzzles each, 375 for the forum in 2011). The puzzles that the players find very hard are at level 3. A puzzle with 17 clues, the minimum, is usually easy.*

The two lists of the forum (2011 and 2019) were collected by the players in the thread [The hardest sudokus](https://forum.sudoked.com/viewtopic.php?t=6539) of the [Sudoku Players' Forum](https://forum.sudoked.com/). 

## The hardest puzzles

| Score | Pair score | Puzzle | |
|---|---|---|---|
| **207** | 0 | `..............1..2..3.4..5....6....7..4.3..9...9.5..8...54..8.9.3.....4.....8..1.` | **Funny Bone** (found here) |
| 206 | 0 | `........1.....2..3.34.1..5........4..46.5.1..7....8........5......9..56..65.3...4` | forum |
| 205 | 0 | `..3......4...8..36..8...1...4..6..73...9..........2..5..4.7..686........7..6..5..` | forum |
| 187 | 0 | `........3..1..56...9..4..7......9.5.7.......8.5.4.2....8..2..9...35..1..6........` | Fata Morgana |
| 180 | 0 | `.......39.....1..5..3.5.8....8.9...6.7...2...1..4.......9.8..5..2....6..4..7.....` | Golden Nugget |
| 151 | 0 | `1....7.9..3..2...8..96..5....53..9...1..8...26....4...3......1..4......7..7...3..` | AI Escargot |
| 123 | **110** | `12..56.8..57......6.8....1....5.1.....1.68.....572.........285..1......3.76.....4` | by mith |
| 145 | 91 | `57....9..........8.1.........168..4......28.9..2.9416.....2.....6.9.82.4...41.6..` | Loki |
| 0 | 0 | `8..........36......7..9.2...5...7.......457.....1...3...1....68..85...1..9....4..` | Everest (level 2) |

The pair score is explained below. More puzzles are in [`data/hardest.csv`](data/hardest.csv).

![Scores](figures/fig2_scores.png)

*Scores of the puzzles of level 3, in a sample of 1000 puzzles of the forum (2019, rating above 11).*

Funny Bone is not in the list of the [Sudoku Players' Forum](https://forum.sudoked.com/viewtopic.php?t=6539) of May 2019 (2.1 million puzzles). The largest score in this list is 206.

We do not know if 207 is the maximum.

## And with false *pairs* of candidates

We can further extend the idea, and compute, for each pair of candidates $c, d$ (there are around $729 \times 728 / 2 = 265\,356$ such pairs), the quantity

$$ m_{c,d} = \max_{x \in P} \ (x_c + x_d). $$

If $m_{c,d} < 2$, then $c$ and $d$ are not both true, and we can add the inequality $x_c + x_d \le 1$. This gives a smaller polytope, and we start again. The **pair score** is the number of false candidates which are left at the end.

This is much stronger (and much longer to compute). Funny Bone is solved after one round. Actually, it is the same for all the 48 766 puzzles of the forum in 2019 with a rating above 11.

The first puzzle that we found which resists is **Loki**, created by mith (Philip Newman) in 2022: 91 false candidates are left. This is related to the work of Denis Berthier [2, 3]. He classifies the puzzles by their *T&E-depth*: the number of nested assumptions which are needed to solve them by trial and error, when the only other rules are the unique candidate and the unique position. He noticed that Loki has depth 3, while all the puzzles known before had depth at most 2. His repository [4] contains 158 276 puzzles of depth 3, all found by mith. We computed their pair scores, and the largest one is **110**. We do not know if 110 is the maximum.

## Use it

```bash
git clone https://github.com/davidgontier/sudoku-polytope
cd sudoku-polytope
pip install -e ".[plot]"

python scripts/measure.py "8..........36......7..9.2...5...7.......457.....1...3...1....68..85...1..9....4.."
python scripts/measure.py --pairs "57....9..........8.1.........168..4......28.9..2.9416.....2.....6.9.82.4...41.6.."
python scripts/search_hardest.py --minutes 10
python scripts/check_loki.py
python scripts/plot_figures.py
```

or, in Python,

```python
from sudokupolytope import difficulty

difficulty(".......39.....1..5..3.5.8....8.9...6.7...2...1..4.......9.8..5..2....6..4..7.....")
# Difficulty(level=3, score=180, rounds=2, first=180)
```

To find Funny Bone, we started from 5 898 puzzles of the forum, and expanded 1 112 puzzles in about 80 minutes on two cores. This gives about 2 million neighbors. The script `search_hardest.py` starts from the ones in `data/hardest.csv`. Can you find 208?

| File | Content |
|---|---|
| `grid.py` | read a puzzle, and solve it |
| `polytope.py` | the polytope, the levels and the score |
| `certificate.py` | exact proof of a score |
| `pairs.py` | the pair score |
| `rules.py` | the classical rules |
| `forcing.py` | the fast bounds (the first one is the method T&E(1) of [2]) |
| `canonical.py` | the symmetries |
| `search.py` | the neighbors of a puzzle |

The statistics come from the lists collected in [tdoku](https://github.com/t-dillon/tdoku) (see `scripts/compute_statistics.py`).

## References

1. J. S. Provan, *Sudoku: Strategy Versus Structure*, The American Mathematical Monthly 116 (2009), 702-707, [doi:10.4169/193009709X460822](https://doi.org/10.4169/193009709X460822).
2. D. Berthier, *Pattern-Based Constraint Satisfaction and Logic Puzzles*, Lulu Press (2012), [arXiv:1304.1628](https://arxiv.org/abs/1304.1628).
3. D. Berthier, *Hierarchical Classifications in Constraint Satisfaction*, Lulu Press (2023), [ResearchGate](https://www.researchgate.net/publication/374508822_Hierarchical_Classifications_in_Constraint_Satisfaction).
4. D. Berthier, *Classifications of T&E(3) Sudokus* (2023), with the puzzles of mith, [GitHub](https://github.com/denis-berthier/Classifications-of-TE3-Sudokus).

The elimination of the candidates with $m_c < 1$ is a standard idea in integer programming. For Sudoku, it is also in the work of [RihoWorks](https://github.com/RihoWorks/sudoku-sa2) (December 2026), with exact certificates.


## License

The code is under the [MIT license](LICENSE).
