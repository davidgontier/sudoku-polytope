import pytest

PUZZLES = {
    # (puzzle, level, score)
    "easy": (
        ".......8......71..789..2.....74..3..2..7.15..5...862......6.95.342......6......3.",
        1,
        0,
    ),
    "talk": (
        ".23..9.819172.8.6.58..1.7..89......67356812..1..9..837..9.2...8.781.49..25189.6..",
        2,
        0,
    ),
    "everest": (
        "8..........36......7..9.2...5...7.......457.....1...3...1....68..85...1..9....4..",
        2,
        0,
    ),
    "golden nugget": (
        ".......39.....1..5..3.5.8....8.9...6.7...2...1..4.......9.8..5..2....6..4..7.....",
        3,
        180,
    ),
}


@pytest.fixture(params=PUZZLES)
def example(request):
    return PUZZLES[request.param]


@pytest.fixture
def golden():
    return PUZZLES["golden nugget"][0]
