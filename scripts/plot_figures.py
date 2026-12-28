"""Plot the figures of the README, from the files in data/."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sudokupolytope import parse, solve
from sudokupolytope.polytope import eliminate

ROOT = Path(__file__).parents[1]
INK, MUTED, LINE = "#1f1f1e", "#6b6a66", "#d9d8d3"
LEVELS = ("#b7d3f6", "#5598e7", "#184f95")  # from easy to hard
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.edgecolor": LINE})
plt.rcParams.update({"xtick.color": MUTED, "ytick.color": INK, "axes.labelcolor": MUTED})


def read_hardest():
    with open(ROOT / "data" / "hardest.csv") as file:
        return list(csv.DictReader(line for line in file if not line.startswith("#")))


def clean(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)


def plot_levels(statistics):
    """Proportion of the three levels in each list."""
    fig, ax = plt.subplots(figsize=(7.5, 2.9), layout="constrained")
    names = list(statistics)[::-1]
    left = np.zeros(len(names))
    for level, color in enumerate(LEVELS):
        part = np.array(
            [statistics[n]["levels"][level] / statistics[n]["sample"] for n in names]
        )
        part *= 100
        bars = ax.barh(
            names, part, left=left, color=color, height=0.62, edgecolor="white", linewidth=2
        )
        labels = [f"{p:.0f} %" if p >= 5 else "" for p in part]
        ax.bar_label(
            bars, labels, label_type="center", color="white" if level == 2 else INK, fontsize=9
        )
        ax.plot([], [], "s", color=color, markersize=9, label=f"level {level + 1}")
        left += np.array(part)
    ax.set_xlim(0, 100)
    ax.set_xticks([])
    clean(ax)
    ax.spines["bottom"].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3, frameon=False)
    fig.savefig(ROOT / "figures" / "fig1_levels.png", dpi=200)
    plt.close(fig)


def plot_scores(statistics, hardest):
    """Distribution of the scores for the puzzles of level 3, and some famous puzzles."""
    scores = statistics["Forum, 2019, rating > 11"]["scores"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6), layout="constrained")
    top = max(int(row["score"]) for row in hardest)
    counts, _, _ = ax.hist(scores, np.arange(132, top + 5, 4), color=LEVELS[1], rwidth=0.88)
    height = counts.max()
    famous = [r for r in hardest if r["name"] and int(r["score"]) > 0]
    famous.append({"name": "Found here", "score": top})
    for n, row in enumerate(sorted(famous, key=lambda r: int(r["score"]))):
        score, y = int(row["score"]), height * (1.12 + 0.1 * n)
        ax.plot([score, score], [0, y], color=INK, linewidth=0.8)
        ax.text(score - 0.7, y, f"{row['name']}, {score}", ha="right", va="center", fontsize=9)
    ax.set_xlabel("score")
    ax.set_ylabel("number of puzzles")
    clean(ax)
    fig.savefig(ROOT / "figures" / "fig2_scores.png", dpi=200)
    plt.close(fig)


def plot_hardest(row):
    """The hardest puzzle, with the candidates which are left when the method is stuck."""
    grid = parse(row["puzzle"])
    solution = solve(grid)
    alive = eliminate(grid)[1].reshape(81, 9)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.9), layout="constrained")
    for ax in axes:
        for k in range(10):
            width = 1.8 if k % 3 == 0 else 0.6
            color = INK if k % 3 == 0 else "#a5a49f"
            ax.plot([k, k], [0, 9], color=color, linewidth=width, zorder=3 if k % 3 == 0 else 2)
            ax.plot([0, 9], [k, k], color=color, linewidth=width, zorder=3 if k % 3 == 0 else 2)
        ax.set(xlim=(-0.1, 9.1), ylim=(9.1, -0.1), aspect="equal")
        ax.axis("off")
        for cell in np.flatnonzero(grid):
            i, j = divmod(cell, 9)
            ax.text(j + 0.5, i + 0.53, grid[cell], ha="center", va="center", fontsize=18)
    for cell, k in zip(*np.nonzero(alive), strict=True):
        i, j = divmod(cell, 9)
        true = solution[cell] == k + 1
        axes[1].text(
            j + 0.2 + 0.3 * (k % 3),
            i + 0.22 + 0.3 * (k // 3),
            k + 1,
            ha="center",
            va="center",
            fontsize=7,
            color=INK if true else LEVELS[1],
            fontweight="bold" if true else "normal",
        )
    axes[0].set_title("the puzzle", fontsize=10)
    axes[1].set_title(
        f"the candidates which are left ({row['score']} false, in blue)", fontsize=10
    )
    fig.savefig(ROOT / "figures" / "fig3_hardest.png", dpi=200)
    plt.close(fig)


def main():
    with open(ROOT / "data" / "statistics.json") as file:
        statistics = json.load(file)
    hardest = read_hardest()
    plot_levels(statistics)
    plot_scores(statistics, hardest)
    plot_hardest(max(hardest, key=lambda row: int(row["score"])))


if __name__ == "__main__":
    main()
