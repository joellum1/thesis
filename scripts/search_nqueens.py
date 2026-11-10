"""
Search mechanism

Methods
    partial-check: adds queen (either a correct one from stored solution or an incorrect one) and check whether model continues or halts on wrong queen
    greedy: adds queen to the row (without an existing queen) that it is most confident about
    beam: keeps the best few boards per puzzle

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
    """Adds one queen in a row without one, in a cell that is not in the solution (unattacked if possible, otherwise any)"""
    n = int(inputs.shape[1] ** 0.5)
    wrong = np.repeat(rows_to_fill(inputs, n), n, -1) & (labels != Token.QUEEN)
    unattacked = wrong & legal_cells(inputs, n).reshape(len(inputs), -1)
    boards = inputs.copy()
    for i in range(len(boards)):
        cells = unattacked[i] if unattacked[i].any() else wrong[i]
        boards[i, rng.choice(np.flatnonzero(cells))] = Token.QUEEN
    return boards


def judges(inputs, boards, scores, halt):
    """
    Ways to rate a board from one model run, without any puzzle rules. Higher should mean the board can still be solved.

    inputs: the original puzzles
    boards: the same puzzles plus queens the search added
    scores: queen scores (boards, n, n)
    """
    n = scores.shape[-1]
    to_fill = rows_to_fill(boards, n)
    num_to_fill = np.maximum(to_fill.sum(-1), 1)

    # How sure the model is of its top column in each row (log of its share in a softmax over the row)
    top = scores.max(-1, keepdims=True)
    row_confidence = -np.log(np.exp(scores - top).sum(-1))
    added = (boards != inputs).reshape(-1, n, n)

    return {
        "halt score": halt,
        "mean row confidence": (row_confidence * to_fill).sum(-1) / num_to_fill,
        "weakest row confidence": np.where(to_fill, row_confidence, np.inf).min(-1),
        "rows the model fills": ((top[..., 0] > 0) & to_fill).sum(-1) / num_to_fill,
        "added queens' score": np.where(added, scores, np.inf).reshape(len(boards), -1).min(-1),
    }


def check_partial_boards(model, data_path, steps_list, batch_size, device, rng):
    inputs, labels = load_puzzles(data_path)
    n = int(inputs.shape[1] ** 0.5)
    missing = rows_to_fill(inputs, n).sum(-1)

    boards = {}
    for fraction in (0, 0.25, 0.5, 0.75):
        boards[f"{fraction:.0%} of missing queens added"] = add_right_queens(inputs, labels, np.round(fraction * missing).astype(int), rng)

    # Pairs with the same number of added queens, where only the last queen differs: right or wrong
    depths = {"1 queen": np.ones_like(missing), "25% of queens": np.maximum(1, np.round(0.25 * missing)).astype(int)}
    for depth, how_many in depths.items():
        boards[f"{depth}, all right"] = add_right_queens(inputs, labels, how_many, rng)
        boards[f"{depth}, last wrong"] = add_wrong_queen(add_right_queens(inputs, labels, how_many - 1, rng), labels, rng)

    for steps in steps_list:
        print(f"\n{data_path}, {len(inputs)} test puzzles, {steps} steps per run (row reading)")
        print(f"{'board':<32}{'solved':>10}{'halt > 0':>12}")
        judged = {}
        for name, board in boards.items():
            scores, halt = queen_scores(model, board, steps, batch_size, device)
            rate = solved(inputs, decode_rows(board, scores, n)).mean()
            print(f"{name:<32}{rate:>10.3f}{(halt > 0).mean():>12.3f}")
            judged[name] = judges(inputs, board, scores, halt)

        # Same puzzle, same number of queens: how often does each judge rate the right board higher? Ties count half.
        print(f"\n{'right board rated higher by':<32}" + "".join(f"{depth:>16}" for depth in depths))
        for judge in next(iter(judged.values())):
            shares = []
            for depth in depths:
                right, wrong = judged[f"{depth}, all right"][judge], judged[f"{depth}, last wrong"][judge]
                shares.append(((right > wrong) + 0.5 * (right == wrong)).mean())
            print(f"{judge:<32}" + "".join(f"{share:>16.3f}" for share in shares))
        print("(0.5 = can't tell, 1.0 = always picks the right board)")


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


def beam(model, inputs, width, steps_per_run, batch_size, device, judge="path"):
    """
    Keeps the 'width' number of best boards per puzzle. Each round, every board offers its 'width' highest-scoring cells
    (in rows without a queen) and the best 'width' of the new boards are kept.

    judge="path": rates a board by the summed log-probability of the queens the search added
    judge from judges(): runs the model on every new board and rates it by that judge

    Returns the best board per puzzle, the final beam (puzzles, width, cells), which beam slots hold a board, 
    and the recursion steps used on each puzzle.
    """
    n = int(inputs.shape[1] ** 0.5)
    boards = np.repeat(inputs[:, None], width, 1)
    values = np.full((len(inputs), width), -np.inf)
    values[:, 0] = 0  # the beam starts with just the puzzle, the other slots are empty
    scores = np.zeros((len(inputs), width, n, n), dtype=np.float32)
    steps_used = np.zeros(len(inputs), dtype=np.int64)
    first_round = True

    while True:
        # Every board of a puzzle has the same number of queens, so checking the first is enough
        active = np.flatnonzero(rows_to_fill(boards[:, 0], n).any(-1))
        if len(active) == 0:
            best = boards[np.arange(len(inputs)), values.argmax(-1)]
            return best, boards, values > -np.inf, steps_used

        b, v = boards[active], values[active]
        if judge == "path" or first_round:
            alive = v > -np.inf
            s = np.zeros((len(active), width, n, n), dtype=np.float32)
            s[alive], _ = queen_scores(model, b[alive], steps_per_run, batch_size, device)
            steps_used[active] += alive.sum(-1) * steps_per_run
            scores[active] = s
        first_round = False

        # Each board offers its 'width' best cells, rated by log-probability over the cells it could fill
        to_fill = rows_to_fill(b.reshape(-1, n * n), n).reshape(len(active), width, n, 1)
        cell_scores = np.where(to_fill, scores[active], -np.inf).reshape(len(active), width, -1)
        log_prob = torch.log_softmax(torch.from_numpy(cell_scores), -1).numpy()
        cells = np.argsort(-cell_scores, -1, kind="stable")[..., :width]
        new_values = (v[..., None] + np.take_along_axis(log_prob, cells, -1)).reshape(len(active), -1)
        new_boards = np.repeat(b[:, :, None], width, 2)
        np.put_along_axis(new_boards, cells[..., None], Token.QUEEN, -1)
        new_boards = new_boards.reshape(len(active), width * width, -1)

        # The same board can come from adding queens in a different order: keep only its best rated copy
        for i in range(len(active)):
            order = np.argsort(-new_values[i], kind="stable")
            first = order[np.unique(new_boards[i, order], axis=0, return_index=True)[1]]
            copy = np.ones(width * width, dtype=bool)
            copy[first] = False
            new_values[i, copy] = -np.inf

        if judge != "path":
            alive = new_values > -np.inf
            new_scores = np.zeros((len(active), width * width, n, n), dtype=np.float32)
            new_scores[alive], halt = queen_scores(model, new_boards[alive], steps_per_run, batch_size, device)
            steps_used[active] += alive.sum(-1) * steps_per_run
            puzzles = np.repeat(inputs[active, None], width * width, 1)
            new_values[alive] = judges(puzzles[alive], new_boards[alive], new_scores[alive], halt)[judge]

        keep = np.argsort(-new_values, -1, kind="stable")[:, :width]
        boards[active] = np.take_along_axis(new_boards, keep[..., None], 1)
        values[active] = np.take_along_axis(new_values, keep, 1)
        if judge != "path":  # the kept boards were already run, so reuse their scores next round
            scores[active] = np.take_along_axis(new_scores, keep[..., None, None], 1)


def pick_by_halt(model, final, filled, steps_per_run, batch_size, device):
    halt = np.full(filled.shape, -np.inf)
    _, halt[filled] = queen_scores(model, final[filled], steps_per_run, batch_size, device)
    return final[np.arange(len(final)), halt.argmax(-1)]


def report(results, steps_used, groups, title, out, inputs):
    header = ["group", "puzzles"] + list(results)
    rows = [[name, int(mask.sum())] + [f"{valid[mask].mean():.3f}" for valid in results.values()] for name, mask in groups.items()]
    print(f"{title}\n")
    print("".join(f"{h:>16}" for h in header))
    for row in rows:
        print("".join(f"{str(v):>16}" for v in row))
    print("\nRecursion steps per puzzle: " + ", ".join(f"{k}: {used.mean():.0f}" for k, used in steps_used.items()))

    with open(f"{out}.csv", "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)
    np.savez(f"{out}.npz", inputs=inputs, **{f"valid {k}": v for k, v in results.items()},
             **{f"steps used {k}": v for k, v in steps_used.items()})
    print(f"\nSaved {out}.csv and .npz")


def run_greedy(model, data_path, steps_list, batch_size, device, rng, checkpoint):
    inputs, groups = load_test_set(data_path)

    results, steps_used = {}, {}
    for steps in steps_list:
        boards, steps_used[f"greedy {steps}"] = greedy(model, inputs, steps, batch_size, device)
        results[f"greedy {steps}"] = solved(inputs, boards)
    results["random"] = solved(inputs, greedy(model, inputs, 0, batch_size, device, rng)[0])

    title = f"Fraction of valid boards on {data_path}, greedy search (column = steps per model run)"
    output = f"{checkpoint}_search_greedy"
    report(results, steps_used, groups, title, output, inputs)


def run_beam(model, data_path, widths, steps_per_run, judge, halt_pick, batch_size, device, checkpoint):
    inputs, groups = load_test_set(data_path)

    results, steps_used = {}, {}
    for width in widths:
        best, final, filled, steps_used[f"beam {width}"] = beam(model, inputs, width, steps_per_run, batch_size, device, judge)
        results[f"beam {width}"] = solved(inputs, best)

        if halt_pick:
            results[f"beam {width} by halt"] = solved(inputs, pick_by_halt(model, final, filled, steps_per_run, batch_size, device))
            steps_used[f"beam {width} by halt"] = steps_used[f"beam {width}"] + filled.sum(-1) * steps_per_run
        
        valid = solved(np.repeat(inputs, width, 0), final.reshape(len(inputs) * width, -1)).reshape(len(inputs), width)
        results[f"beam {width} any"] = (valid & filled).any(-1)
        if halt_pick: 
            results[f"beam {width} random"] = (valid & filled).sum(-1) / filled.sum(-1)

    title = f"Fraction of valid boards on {data_path}, beam search rated by {judge}, {steps_per_run} steps per model run (column = width)"
    output = f"{checkpoint}_search_beam_{judge.replace(' ', '_')}" + ("_halt" if halt_pick else "")
    report(results, steps_used, groups, title, output, inputs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--method", choices=["partial-check", "greedy", "beam"], required=True)
    parser.add_argument("--steps-per-run", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--width", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--judge", default="path", choices=["path", "halt score", "mean row confidence", "weakest row confidence", "rows the model fills", "added queens' score"])
    parser.add_argument("--halt-pick", action="store_true")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, config = load_model(args.checkpoint, device)
    data_path = config["data_paths"][0]
    rng = np.random.default_rng(args.seed)

    if args.method == "partial-check":
        check_partial_boards(model, data_path, args.steps_per_run, args.batch_size, device, rng)
    elif args.method == "greedy":
        run_greedy(model, data_path, args.steps_per_run, args.batch_size, device, rng, args.checkpoint)
    else:
        run_beam(model, data_path, args.width, args.steps_per_run[0], args.judge, args.halt_pick, args.batch_size, device, args.checkpoint)


if __name__ == "__main__":
    main()
