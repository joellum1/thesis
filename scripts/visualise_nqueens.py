"""
Draws TRM's N-Queens board at several recursion steps (outer recursion)

Green queen = given
Blue queen = predicted
Red circle = attacks another queen
Green X = given queen dropped

Usage:
    python -m scripts.visualise_nqueens --checkpoint checkpoints/<project>/<run>/step_N
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluators.nqueens_utils import Token, batch_verify_nqueens
from scripts.analyse_nqueens import load_model, load_test_set, predict_at_steps


def attacking_queens(queens):
    """Queens that share a row, column or diagonal with another queen."""
    return [
        (r, c) for r, c in queens
        if any(
            (r, c) != (r2, c2) 
            and (
                r == r2 
                or c == c2 
                or abs(r - r2) == abs(c - c2)
            ) 
            for r2, c2 in queens
        )
    ]


def draw_board(ax, board, input_board, title, title_color="black"):
    n = len(board)
    for r in range(n):
        for c in range(n):
            ax.add_patch(
                patches.Rectangle(
                    (c, n - 1 - r), 
                    1, 
                    1, 
                    facecolor="#F0D9B5" 
                    if (r + c) % 2 == 0 
                    else "#B58863"
                )
            )

    queens = [tuple(q) for q in np.argwhere(board == Token.QUEEN).tolist()]
    given = [tuple(q) for q in np.argwhere(input_board == Token.QUEEN).tolist()]

    for r, c in queens:
        ax.text(
            c + 0.5, 
            n - 1 - r + 0.5, 
            "♛", 
            fontsize=min(20, 140 // n), 
            ha="center", 
            va="center",
            color="#2E7D32" if (r, c) in given else "#1565C0"
        )

    for r, c in attacking_queens(queens):
        ax.add_patch(
            patches.Circle(
                (c + 0.5, n - 1 - r + 0.5), 
                0.45, 
                fill=False, 
                edgecolor="red", 
                linewidth=1.5
            )
        )

    for r, c in given:
        if (r, c) not in queens:
            ax.text(
                c + 0.5, 
                n - 1 - r + 0.5, 
                "X", 
                fontsize=min(16, 110 // n), 
                ha="center", 
                va="center", 
                color="#2E7D32", 
                fontweight="bold"
            )

    ax.set_xlim(0, n)
    ax.set_ylim(0, n)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=9, color=title_color, fontweight="bold")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num-puzzles", type=int, default=6)
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--reading", choices=["cell", "row"], default="row")
    parser.add_argument("--puzzle", type=int, nargs="+", default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, config = load_model(args.checkpoint, device)
    all_inputs, _ = load_test_set(config["data_paths"][0])

    # Choose at random so the figure isn't biased towards puzzles the model happens to solve.
    # An input with several solutions is stored several times, so keep one copy of each.
    if args.puzzle:
        chosen = np.array(args.puzzle)
    else:
        chosen = np.random.default_rng(args.seed).permutation(len(all_inputs))[:args.num_puzzles]
    inputs = all_inputs[chosen]

    predictions = predict_at_steps(model, inputs, args.steps, device, reading=args.reading)

    size = int(len(inputs[0]) ** 0.5)
    grid = lambda row: row.reshape(size, size)
    fig, axes = plt.subplots(
        len(inputs), 
        len(args.steps) + 1, 
        figsize=(2 * (len(args.steps) + 1), 2.3 * len(inputs)), 
        squeeze=False
    )

    for i, puzzle in enumerate(inputs):
        draw_board(axes[i, 0], grid(puzzle), grid(puzzle), f"Input #{chosen[i]}")

    for j, step in enumerate(args.steps, start=1):
        valid = batch_verify_nqueens(torch.from_numpy(inputs), torch.from_numpy(predictions[step])).numpy()

        print(f"Step {step}: {valid.sum()}/{len(valid)} chosen puzzles valid")
        for i, puzzle in enumerate(inputs):
            draw_board(axes[i, j], grid(predictions[step][i]), grid(puzzle),
                       f"Step {step}: {'valid' if valid[i] else 'invalid'}", "green" if valid[i] else "red")

    fig.tight_layout()
    out = args.out or f"{args.checkpoint}_boards_seed{args.seed}.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
