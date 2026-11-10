"""
Trains a new halt head (the judge) on top of a frozen TRM, to say whether a board can still be solved.

Usage:
    python -m scripts.train_judge --checkpoint checkpoints/<project>/<run>/step_N
"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F

from evaluators.nqueens_utils import decode_rows, rows_to_fill
from scripts.analyse_nqueens import load_model
from scripts.check_nqueens import load_puzzles, logits_at_step
from scripts.search_nqueens import add_right_queens, add_wrong_queen, queen_scores, solved


def make_boards(model, inputs, labels, steps, batch_size, device, rng):
    """
    Boards like the ones search sees, and whether each can still be solved.
    Each board gets some right queens and then one more queen, right or wrong, so both kinds have the same number
    of queens. Half of all boards are then finished by the model's row reading, so the judge also sees finished
    boards with mistakes anywhere.
    """
    n = int(inputs.shape[1] ** 0.5)
    missing = rows_to_fill(inputs, n).sum(-1)
    boards = add_right_queens(inputs, labels, rng.integers(0, missing), rng)  # leaves at least one row to fill
    wrong = rng.random(len(boards)) < 0.5
    boards[wrong] = add_wrong_queen(boards[wrong], labels[wrong], rng)
    boards[~wrong] = add_right_queens(boards[~wrong], labels[~wrong], np.ones((~wrong).sum(), dtype=int), rng)
    can_solve = ~wrong

    finish = rng.random(len(boards)) < 0.5
    scores, _ = queen_scores(model, boards[finish], steps, batch_size, device)
    boards[finish] = decode_rows(boards[finish], scores, n)
    can_solve[finish] = solved(inputs[finish], boards[finish])
    return boards, can_solve, finish


def judge_data(model, inputs, labels, steps_list, batch_size, device, rng):
    """Boards at every step count: the halt head's input for each, the original halt logits, the targets and which boards are finished."""
    features, halts, targets, finished = [], [], [], []
    for steps in steps_list:
        boards, can_solve, finish = make_boards(model, inputs, labels, steps, batch_size, device, rng)
        _, halt, f = logits_at_step(model, boards, steps, batch_size, device, return_features=True)
        features.append(f)
        halts.append(halt)
        targets.append(can_solve)
        finished.append(finish)
    return np.concatenate(features), np.concatenate(halts), np.concatenate(targets), np.concatenate(finished)


def ranked_right(values, can_solve):
    """How often a board that can be solved gets a higher value than one that can't"""
    right, wrong = np.sort(values[can_solve]), np.sort(values[~can_solve])
    if len(right) == 0 or len(wrong) == 0:
        return np.nan
    below = np.searchsorted(wrong, right, "left")
    ties = np.searchsorted(wrong, right, "right") - below
    return (below + 0.5 * ties).sum() / (len(right) * len(wrong))


def train_head(features, targets, epochs, device):
    """Logistic regression on the halt head's input: a new weight and bias for the halt logit."""
    features = torch.from_numpy(features).to(device)
    targets = torch.from_numpy(targets).float().to(device)
    weight = torch.zeros(features.shape[1], device=device, requires_grad=True)
    bias = torch.zeros((), device=device, requires_grad=True)
    optimizer = torch.optim.Adam([weight, bias], lr=1e-2)

    for epoch in range(epochs):
        for batch in torch.randperm(len(features), device=device).split(1024):
            loss = F.binary_cross_entropy_with_logits(features[batch] @ weight + bias, targets[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 10 == 0:
            with torch.no_grad():
                logits = features @ weight + bias
                loss = F.binary_cross_entropy_with_logits(logits, targets)
                accuracy = ((logits > 0) == (targets > 0)).float().mean()
            print(f"epoch {epoch + 1}: loss {loss:.3f}, accuracy {accuracy:.3f}")
    return weight.detach().cpu(), bias.detach().cpu()


def save_judge(checkpoint, weight, bias):
    """Copies the checkpoint with the halt logit's weights replaced (the continue logit is kept)."""
    state_dict = torch.load(checkpoint, map_location="cpu")
    weight_key = [k for k in state_dict if k.endswith("q_head.weight")]
    bias_key = [k for k in state_dict if k.endswith("q_head.bias")]
    assert len(weight_key) == 1 and len(bias_key) == 1
    state_dict[weight_key[0]][0] = weight
    state_dict[bias_key[0]][0] = bias
    torch.save(state_dict, f"{checkpoint}_judge")
    print(f"\nSaved {checkpoint}_judge")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[4, 8, 16], help="steps per model run to train for")
    parser.add_argument("--boards-per-puzzle", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, config = load_model(args.checkpoint, device)
    data_path = config["data_paths"][0]
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    inputs, labels = load_puzzles(data_path, "train")
    inputs, labels = np.repeat(inputs, args.boards_per_puzzle, 0), np.repeat(labels, args.boards_per_puzzle, 0)
    features, _, targets, _ = judge_data(model, inputs, labels, args.steps, args.batch_size, device, rng)
    print(f"{data_path} train: {len(targets)} boards, {targets.mean():.2f} can be solved\n")
    weight, bias = train_head(features, targets, args.epochs, device)

    # Held-out check on test puzzles: how often a board that can be solved is rated above one that can't (0.5 = can't tell).
    # Partial and finished boards are compared separately, so the judge can't score by telling them apart.
    inputs, labels = load_puzzles(data_path, "test")
    print(f"\n{'test boards':<16}" + "".join(f"{h:>20}" for h in ["partial: original", "partial: new", "finished: original", "finished: new"]))
    for steps in args.steps:
        features, halt, targets, finished = judge_data(model, inputs, labels, [steps], args.batch_size, device, rng)
        judge = features @ weight.numpy() + bias.numpy()
        shares = [ranked_right(values[kind], targets[kind]) for kind in (~finished, finished) for values in (halt, judge)]
        print(f"{f'{steps} steps':<16}" + "".join(f"{share:>20.3f}" for share in shares))

    save_judge(args.checkpoint, weight, bias)


if __name__ == "__main__":
    main()
