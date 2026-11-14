"""
Search mechanism

Methods
    partial-check: adds queen (either a correct one from stored solution or an incorrect one) and check whether model continues or halts on wrong queen
    greedy: adds queen to the row (without an existing queen) that it is most confident about
    beam: keeps the best few boards per puzzle
    mcts: tree search (model's queen scores guides search, and trained judge evaluates board state)

Usage:
    python -m scripts.search_nqueens --checkpoint checkpoints/<project>/<run>/step_N --method greedy
"""

import argparse
import csv
import os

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


class Node:
    """A board in the search tree"""

    def __init__(self, parent, cell, prior):
        self.parent = parent
        self.cell = cell    # position of new queen
        self.prior = prior  # model confidence of new queen
        self.board = None
        self.value = None   # judge confidence that this board can be solved
        self.children = []
        self.visits = 0
        self.value_sum = 0.0

    def child_score(self, child, exploration):
        """Potential of a child"""
        q = child.value_sum / child.visits if child.visits else self.value_sum / self.visits
        return q + exploration * child.prior * np.sqrt(self.visits) / (1 + child.visits)


def evaluate(model, puzzles, nodes, cache, children, steps_per_run, batch_size, device, uniform_priors=False):
    """
    Runs the model on each node's board, unless that puzzle has already seen the same board (same queens, different order).
    Sets each node's value and makes children for its 'children' highest-scoring cells.
    Returns how many model runs were needed per node.
    """
    for node in nodes:
        if node.board is None:
            node.board = node.parent.board.copy()
            node.board[node.cell] = Token.QUEEN
    keys = [np.flatnonzero(node.board == Token.QUEEN).tobytes() for node in nodes]
    new = [j for j, (i, key) in enumerate(zip(puzzles, keys)) if key not in cache[i]]

    if new:
        boards = np.stack([nodes[j].board for j in new])
        scores, halt = queen_scores(model, boards, steps_per_run, batch_size, device)
        n = scores.shape[-1]
        to_fill = rows_to_fill(boards, n)[:, :, None]
        cell_scores = np.where(to_fill, scores, -np.inf).reshape(len(new), -1)
        priors = torch.softmax(torch.from_numpy(cell_scores), -1).numpy()
        cells = np.argsort(-cell_scores, -1, kind="stable")[:, :children]
        for row, j in enumerate(new):
            cells_j = cells[row][cell_scores[row, cells[row]] > -np.inf] if to_fill[row].any() else []

            prior_j = priors[row, cells_j] / priors[row, cells_j].sum() if len(cells_j) else []
            if uniform_priors and len(cells_j):
                prior_j = np.full(len(cells_j), 1 / len(cells_j))

            cache[puzzles[j]][keys[j]] = (1 / (1 + np.exp(-halt[row])), list(zip(cells_j, prior_j)))

    for node, i, key in zip(nodes, puzzles, keys):
        node.value, offers = cache[i][key]
        node.children = [Node(node, cell, prior) for cell, prior in offers]
    runs = np.zeros(len(nodes), dtype=np.int64)
    runs[new] = 1
    return runs


def mcts(model, inputs, simulations, children, steps_per_run, batch_size, device, exploration=1.0, uniform_priors=False):
    """
    Places one queen at a time. Before each, look ahead 'simulations' times before deciding. 

    Each simulation involves picking the child with the best score until it reaches an unseen board
    which gets rated and adds that value to every board that led up to it.

    Queen gets placed on the board that was searched the most.

    Returns the finished boards, every finished board the search rated and its value per puzzle,
    and the recursion steps used on each puzzle.
    """
    puzzles = list(range(len(inputs)))
    cache = [{} for _ in puzzles]
    roots = [Node(None, None, 1.0) for _ in puzzles]
    for root, board in zip(roots, inputs):
        root.board = board.copy()
    steps_used = evaluate(model, puzzles, roots, cache, children, steps_per_run, batch_size, device, uniform_priors) * steps_per_run
    for root in roots:
        root.visits, root.value_sum = 1, root.value

    while True:
        active = [i for i in puzzles if roots[i].children]
        if not active:
            break

        for _ in range(simulations):
            paths = []
            for i in active:
                path = [roots[i]]
                while path[-1].children:
                    node = path[-1]
                    path.append(max(node.children, key=lambda child: node.child_score(child, exploration)))
                paths.append(path)

            # Leaves the model has not run on yet (a finished board that was rated before is reused)
            todo = [j for j, path in enumerate(paths) if path[-1].value is None]
            runs = evaluate(model, [active[j] for j in todo], [paths[j][-1] for j in todo], cache, children, steps_per_run, batch_size, device, uniform_priors)
            steps_used[[active[j] for j in todo]] += runs * steps_per_run

            for path in paths:
                for node in path:
                    node.visits += 1
                    node.value_sum += path[-1].value

        for i in active:
            roots[i] = max(roots[i].children, key=lambda child: child.visits)
            roots[i].parent = None  # lets the rest of the old tree be freed

    finished = [[(value, np.frombuffer(key, dtype=np.int64)) for key, (value, offers) in cache[i].items() if not offers]
                for i in puzzles]
    return np.stack([root.board for root in roots]), finished, steps_used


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


def run_greedy(model, data_path, steps_list, batch_size, device, rng, checkpoint, suffix=""):
    inputs, groups = load_test_set(data_path)

    results, steps_used = {}, {}
    for steps in steps_list:
        boards, steps_used[f"greedy {steps}"] = greedy(model, inputs, steps, batch_size, device)
        results[f"greedy {steps}"] = solved(inputs, boards)
    results["random"] = solved(inputs, greedy(model, inputs, 0, batch_size, device, rng)[0])

    title = f"Fraction of valid boards on {data_path}, greedy search (column = steps per model run)"
    output = f"{checkpoint}_search_greedy"
    report(results, steps_used, groups, title, output + suffix, inputs)


def run_beam(model, data_path, widths, steps_per_run, judge, halt_pick, batch_size, device, checkpoint, suffix=""):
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
    report(results, steps_used, groups, title, output + suffix, inputs)


def run_mcts(model, data_path, simulations_list, children, exploration, uniform_priors, steps_per_run, batch_size, device, checkpoint, suffix=""):
    inputs, groups = load_test_set(data_path)

    results, steps_used = {}, {}
    for simulations in simulations_list:
        name = f"mcts {simulations}"
        boards, finished, steps_used[name] = mcts(model, inputs, simulations, children, steps_per_run, batch_size, device, exploration, uniform_priors)
        results[name] = solved(inputs, boards)
        print(f"{name}: {np.mean([len(rated) for rated in finished]):.1f} finished boards rated per puzzle")

        # Every finished board the search rated: is the best rated one valid, and is any of them valid?
        results[f"{name} best"] = np.zeros(len(inputs), dtype=bool)
        results[f"{name} any"] = np.zeros(len(inputs), dtype=bool)
        for i, rated in enumerate(finished):
            seen = np.repeat(inputs[i:i + 1], len(rated), 0)
            for row, (_, queens) in enumerate(rated):
                seen[row, queens] = Token.QUEEN
            valid = solved(np.repeat(inputs[i:i + 1], len(rated), 0), seen)
            results[f"{name} best"][i] = valid[np.argmax([value for value, _ in rated])]
            results[f"{name} any"][i] = valid.any()

    title = f"Fraction of valid boards on {data_path}, MCTS with {children} children per board, exploration {exploration:g}{', uniform priors' if uniform_priors else ''}, {steps_per_run} steps per model run (column = simulations per queen)"
    output = f"{checkpoint}_search_mcts_explore_{exploration:g}_to_{simulations_list[-1]}" + ("_uniform_priors" if uniform_priors else "")
    report(results, steps_used, groups, title, output + suffix, inputs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--method", choices=["partial-check", "greedy", "beam", "mcts"], required=True)
    parser.add_argument("--steps-per-run", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--width", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--judge", default="path", choices=["path", "halt score", "mean row confidence", "weakest row confidence", "rows the model fills", "added queens' score"])
    parser.add_argument("--halt-pick", action="store_true")
    parser.add_argument("--simulations", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--children", type=int, default=8)
    parser.add_argument("--exploration", type=float, default=1.0)
    parser.add_argument("--uniform-priors", action="store_true")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-path", default=None)    # test set to use instead of the existing one in that checkpoint's config
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, config = load_model(args.checkpoint, device)
    data_path = args.data_path or config["data_paths"][0]
    rng = np.random.default_rng(args.seed)
    suffix = f"_on_{os.path.basename(os.path.normpath(args.data_path))}" if args.data_path else ""

    if args.method == "partial-check":
        check_partial_boards(model, data_path, args.steps_per_run, args.batch_size, device, rng)
    elif args.method == "greedy":
        run_greedy(model, data_path, args.steps_per_run, args.batch_size, device, rng, args.checkpoint, suffix)
    elif args.method == "beam":
        run_beam(model, data_path, args.width, args.steps_per_run[0], args.judge, args.halt_pick, args.batch_size, device, args.checkpoint, suffix)
    else:
        run_mcts(model, data_path, args.simulations, args.children, args.exploration, args.uniform_priors, args.steps_per_run[0], args.batch_size, device, args.checkpoint, suffix)

if __name__ == "__main__":
    main()
