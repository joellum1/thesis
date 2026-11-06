"""
Checks whether the model learnt where a queen should go (even if it had predicted that cell as empty)

Interprets output in three different ways:
    cell: most likely token in each cell
    row: most likely column for the queen (in each row without a given queen)
    row, legal only: same as row but only in columns that no given queen attacks

Usage:
    python -m scripts.check_nqueens --checkpoint checkpoints/<project>/<run>/step_N
"""

import argparse
import os

import numpy as np
import torch

from dataset.common import Token
from evaluators.nqueens_utils import batch_verify_nqueens
from scripts.analyse_nqueens import load_model


def load_puzzles(data_path):
    folder = os.path.join(data_path, "test")
    inputs = np.load(os.path.join(folder, "all__inputs.npy")).astype(np.int32)
    labels = np.load(os.path.join(folder, "all__labels.npy")).astype(np.int32)
    return inputs, labels


@torch.inference_mode()
def logits_at_step(model, inputs, step, batch_size, device):
    """The model's output logits after 'step' recursion steps, shape (puzzles, cells, tokens)."""
    all_logits = []
    for start in range(0, len(inputs), batch_size):
        batch_inputs = torch.from_numpy(inputs[start:start + batch_size]).to(device)
        batch = {
            "inputs": batch_inputs,
            "puzzle_identifiers": torch.zeros(len(batch_inputs), dtype=torch.int32, device=device),
        }
        with torch.device(device):
            carry = model.inner.reset_carry(torch.ones(len(batch_inputs), dtype=torch.bool), model.inner.empty_carry(len(batch_inputs)))

        for _ in range(step):
            carry, logits, _ = model.inner(carry, batch)
        all_logits.append(logits.float().cpu().numpy())
    return np.concatenate(all_logits)


def legal_cells(inputs, n):
    """True where no given queen shares the cell's column or diagonal, shape (puzzles, n, n)."""
    given = (inputs == Token.QUEEN).reshape(-1, n * n).astype(np.int32)
    rows, cols = np.indices((n, n))
    diagonal = rows - cols + n - 1
    anti_diagonal = rows + cols

    # A line is taken if any given queen sits on it
    def taken(line_of_cell, num_lines):
        one_hot = np.eye(num_lines, dtype=np.int32)[line_of_cell.ravel()]
        return (given @ one_hot) > 0

    return (~taken(cols, n)[:, cols]
            & ~taken(diagonal, 2 * n - 1)[:, diagonal]
            & ~taken(anti_diagonal, 2 * n - 1)[:, anti_diagonal])


def rows_to_fill(inputs, n):
    """True for rows without a given queen, shape (puzzles, n)."""
    return ~(inputs == Token.QUEEN).reshape(-1, n, n).any(-1)


def decode_rows(inputs, scores, n, allowed=None):
    """Keeps the given queens and puts one queen in every other row, in its highest-scoring column."""
    scores = scores.reshape(-1, n, n)
    if allowed is not None:
        scores = np.where(allowed, scores, -np.inf)

    board = inputs.reshape(-1, n, n).copy()
    puzzle, row = np.nonzero(rows_to_fill(inputs, n))
    board[puzzle, row, scores.argmax(-1)[puzzle, row]] = Token.QUEEN
    return board.reshape(len(inputs), -1)


def correct_rows(inputs, predictions, labels, n):
    """Fraction of rows without a given queen that exactly match the stored solution."""
    match = (predictions.reshape(-1, n, n) == labels.reshape(-1, n, n)).all(-1)
    return match[rows_to_fill(inputs, n)].mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--step", type=int, default=None, help="Recursion step to read (default: halt_max_steps)")
    parser.add_argument("--batch-size", type=int, default=100)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, config = load_model(args.checkpoint, device)
    data_path = config["data_paths"][0]
    step = args.step or config["arch"]["halt_max_steps"]

    inputs, labels = load_puzzles(data_path)
    n = int(len(inputs[0]) ** 0.5)
    logits = logits_at_step(model, inputs, step, args.batch_size, device)

    cell = logits.argmax(-1).astype(np.int32)
    queen_score = logits[..., Token.QUEEN] - logits[..., Token.EMPTY]
    legal = legal_cells(inputs, n)
    predictions = {
        "cell": cell,
        "row": decode_rows(inputs, queen_score, n),
        "row, legal only": decode_rows(inputs, queen_score, n, legal),
    }

    print(f"{data_path}, {len(inputs)} test puzzles, step {step}\n")
    print(f"{'reading':<20}{'solved':>10}{'correct rows':>14}")
    for name, prediction in predictions.items():
        solved = batch_verify_nqueens(torch.from_numpy(inputs), torch.from_numpy(prediction)).numpy().mean()
        print(f"{name:<20}{solved:>10.3f}{correct_rows(inputs, prediction, labels, n):>14.3f}")

    # Expected scores from picking a random legal column in every row to fill
    to_fill = rows_to_fill(inputs, n)
    chance = np.where(to_fill, 1 / np.maximum(legal.sum(-1), 1), 1.0)
    print(f"{'random legal guess':<20}{chance.prod(-1).mean():>10.3f}{chance[to_fill].mean():>14.3f}")

    new_queens = ((cell == Token.QUEEN) & (inputs != Token.QUEEN)).sum(-1)
    print(f"\nQueens to place per puzzle: {to_fill.sum(-1).mean():.1f}")
    print(f"New queens placed by the cell reading per puzzle: {new_queens.mean():.1f}")


if __name__ == "__main__":
    main()
