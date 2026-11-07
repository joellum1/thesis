"""
Search mechanism

Methods
    partial-check: adds queen (either a correct one from stored solution or an incorrect one) and check whether model continues or halts on wrong queen
    greedy: adds queen to the row (without an existing queen) that it is most confident about

Usage:
    python -m scripts.search_nqueens --checkpoint checkpoints/<project>/<run>/step_N --method greedy
"""

import argparse
import csv

import numpy as np
import torch

from dataset.common import Token
from evaluators.nqueens_utils import batch_verify_nqueens, decode_rows, rows_to_fill
from scripts.analyse_nqueens import load_model, load_test_set
from scripts.check_nqueens import legal_cells, load_puzzles, logits_at_step


def queen_scores(model, boards, steps, batch_size, device):
    """Each cell's queen score (queen logit minus empty logit), shape (boards, n, n), and the halt logits."""
    logits, halt = logits_at_step(model, boards, steps, batch_size, device)
    n = int(boards.shape[1] ** 0.5)
    return (logits[..., Token.QUEEN] - logits[..., Token.EMPTY]).reshape(-1, n, n), halt


def solved(inputs, boards):
    return batch_verify_nqueens(torch.from_numpy(inputs), torch.from_numpy(boards)).numpy()


def add_right_queens(inputs, labels, how_many, rng):
    """Adds how_many[i] random missing queens from the stored solution to puzzle i."""
    boards = inputs.copy()
    for i in range(len(boards)):
        missing = np.flatnonzero((labels[i] == Token.QUEEN) & (inputs[i] != Token.QUEEN))
        boards[i, rng.choice(missing, size=how_many[i], replace=False)] = Token.QUEEN
    return boards


def add_wrong_queen(inputs, labels, rng):
    """Adds one queen in a row without one, in a cell no given queen attacks but that is not in the solution."""
    n = int(inputs.shape[1] ** 0.5)
    wrong = legal_cells(inputs, n) & rows_to_fill(inputs, n)[:, :, None]
    wrong = wrong.reshape(len(inputs), -1) & (labels != Token.QUEEN)
    boards = inputs.copy()
    for i in range(len(boards)):
        boards[i, rng.choice(np.flatnonzero(wrong[i]))] = Token.QUEEN
    return boards


def check_partial_boards(model, data_path, steps_list, batch_size, device, rng):
    inputs, labels = load_puzzles(data_path)
    n = int(inputs.shape[1] ** 0.5)
    missing = rows_to_fill(inputs, n).sum(-1)

    boards = {}
    for fraction in (0, 0.25, 0.5, 0.75):
        boards[f"{fraction:.0%} of missing queens added"] = add_right_queens(inputs, labels, np.round(fraction * missing).astype(int), rng)
    boards["1 right queen added"] = add_right_queens(inputs, labels, np.ones_like(missing), rng)
    boards["1 wrong queen added"] = add_wrong_queen(inputs, labels, rng)

    for steps in steps_list:
        print(f"\n{data_path}, {len(inputs)} test puzzles, {steps} steps per run (row reading)")
        print(f"{'board':<32}{'solved':>10}{'halt > 0':>12}")
        halts = {}
        for name, board in boards.items():
            scores, halts[name] = queen_scores(model, board, steps, batch_size, device)
            rate = solved(inputs, decode_rows(board, scores, n)).mean()
            print(f"{name:<32}{rate:>10.3f}{(halts[name] > 0).mean():>12.3f}")

        # Same puzzle, same number of queens: does the halt score drop when the added queen is wrong? Ties count half.
        right, wrong = halts["1 right queen added"], halts["1 wrong queen added"]
        higher = ((right > wrong) + 0.5 * (right == wrong)).mean()
        print(f"Halt score higher with the right queen than with the wrong one: {higher:.3f} (0.5 = can't tell)")


def greedy(model, inputs, steps_per_run, batch_size, device, rng=None):
    """
    Until every row has a queen: runs the model on each unfinished board and places one queen in the cell
    it scores highest, among rows without a queen. With rng, uses random scores instead (control).
    Returns the finished boards and the recursion steps used on each puzzle.
    """
    n = int(inputs.shape[1] ** 0.5)
    boards = inputs.copy()
    steps_used = np.zeros(len(boards), dtype=np.int64)
    while True:
        to_fill = rows_to_fill(boards, n)
        active = np.flatnonzero(to_fill.any(-1))
        if len(active) == 0:
            return boards, steps_used

        if rng is None:
            scores, _ = queen_scores(model, boards[active], steps_per_run, batch_size, device)
            steps_used[active] += steps_per_run
        else:
            scores = rng.random((len(active), n, n))

        scores = np.where(to_fill[active][:, :, None], scores, -np.inf)
        boards[active, scores.reshape(len(active), -1).argmax(-1)] = Token.QUEEN


def run_greedy(model, data_path, steps_list, batch_size, device, rng, checkpoint):
    inputs, groups = load_test_set(data_path)

    results, steps_used = {}, {}
    for steps in steps_list:
        boards, steps_used[steps] = greedy(model, inputs, steps, batch_size, device)
        results[f"greedy {steps}"] = solved(inputs, boards)
    results["random"] = solved(inputs, greedy(model, inputs, 0, batch_size, device, rng)[0])

    header = ["group", "puzzles"] + list(results)
    rows = [[name, int(mask.sum())] + [f"{valid[mask].mean():.3f}" for valid in results.values()] for name, mask in groups.items()]
    print(f"Fraction of valid boards on {data_path}, greedy search (column = steps per model run)\n")
    print("".join(f"{h:>16}" for h in header))
    for row in rows:
        print("".join(f"{str(v):>16}" for v in row))
    print("\nRecursion steps per puzzle: " + ", ".join(f"greedy {s}: {used.mean():.0f}" for s, used in steps_used.items()))

    out = f"{checkpoint}_search_greedy"
    with open(f"{out}.csv", "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)
    np.savez(f"{out}.npz", inputs=inputs, **{f"valid {k}": v for k, v in results.items()},
             **{f"steps used greedy {k}": v for k, v in steps_used.items()})
    print(f"\nSaved {out}.csv and .npz")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--method", choices=["partial-check", "greedy"], required=True)
    parser.add_argument("--steps-per-run", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, config = load_model(args.checkpoint, device)
    data_path = config["data_paths"][0]
    rng = np.random.default_rng(args.seed)

    if args.method == "partial-check":
        check_partial_boards(model, data_path, args.steps_per_run, args.batch_size, device, rng)
    else:
        run_greedy(model, data_path, args.steps_per_run, args.batch_size, device, rng, args.checkpoint)


if __name__ == "__main__":
    main()
