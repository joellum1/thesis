"""
Scores a checkpoint on every test puzzle at several recursion steps, grouped by difficulty

Usage:
    python -m scripts.analyse_nqueens --checkpoint checkpoints/<project>/<run>/step_N
"""

import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from dataset.common import Token
from evaluators.nqueens_utils import batch_verify_nqueens, decode_rows
from utils.functions import load_model_class


def make_groups(values, bins, unit):
    """{group name: mask} for each (low, high) range of values. high=None means no upper limit."""
    groups = {}
    for low, high in bins:
        mask = (values >= low) & (values <= (high if high is not None else np.inf))
        name = f"{unit} {low}" if low == high else (f"{unit} {low}+" if high is None else f"{unit} {low}-{high}")
        if mask.any():
            groups[name] = mask
    return groups


def load_test_set(data_path):
    folder = os.path.join(data_path, "test")
    inputs = np.load(os.path.join(folder, "all__inputs.npy"))

    # An input with several solutions is stored once per solution, so score each input only once
    inputs, first_row = np.unique(inputs, axis=0, return_index=True)

    groups = {"all": np.ones(len(inputs), dtype=bool)}
    if os.path.exists(os.path.join(folder, "all__difficulty.npy")):
        dead_ends = np.load(os.path.join(folder, "all__difficulty.npy"))[first_row]
        groups.update(make_groups(dead_ends, [(0, 0), (1, 9), (10, 99), (100, None)], "dead ends"))
    else:
        num_solutions = np.load(os.path.join(folder, "all__num_solutions.npy"))[first_row]
        groups.update(make_groups(num_solutions, [(1, 1), (2, 5), (6, None)], "solutions"))
    return inputs.astype(np.int32), groups


def load_model(checkpoint_path, device):
    """Loads a checkpoint and the config it was trained with (all_config.yaml in the same folder)."""
    with open(os.path.join(os.path.dirname(checkpoint_path), "all_config.yaml"), "r") as f:
        config = yaml.safe_load(f)
    with open(os.path.join(config["data_paths"][0], "test", "dataset.json"), "r") as f:
        metadata = json.load(f)

    arch = {k: v for k, v in config["arch"].items() if k not in ("name", "loss")}
    with torch.device(device):
        model = load_model_class(config["arch"]["name"])(dict(
            **arch,
            batch_size=config["global_batch_size"],
            vocab_size=metadata["vocab_size"],
            seq_len=metadata["seq_len"],
            num_puzzle_identifiers=metadata["num_puzzle_identifiers"],
        ))

    # Checkpoints hold torch.compile(ACTLossHead(model)), so strip those prefixes from the names
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict({k.removeprefix("_orig_mod.").removeprefix("model."): v for k, v in state_dict.items()})
    return model.eval(), config


@torch.inference_mode()
def predict_at_steps(model, inputs, steps, device, reading="cell"):
    """
    Returns {step: predictions}, running the recursion once up to the largest step.

    reading="cell" takes most likely token in each cell
    reading="row" puts a queen in each row without one (in its most likely column)
    """
    batch = {
        "inputs": torch.from_numpy(inputs).to(device),
        "puzzle_identifiers": torch.zeros(len(inputs), dtype=torch.int32, device=device),
    }
    with torch.device(device):
        carry = model.inner.reset_carry(torch.ones(len(inputs), dtype=torch.bool), model.inner.empty_carry(len(inputs)))

    predictions = {}
    for step in range(1, max(steps) + 1):
        carry, logits, _ = model.inner(carry, batch)
        if step in steps:
            if reading == "row":
                queen_score = (logits[..., Token.QUEEN] - logits[..., Token.EMPTY]).float().cpu().numpy()
                predictions[step] = decode_rows(inputs, queen_score, int(inputs.shape[1] ** 0.5))
            else:
                predictions[step] = logits.argmax(-1).to(torch.int32).cpu().numpy()
    return predictions


def score(model, inputs, steps, batch_size, device, reading):
    """valid[i, j] is True if puzzle i is solved after steps[j] recursion steps."""
    valid = np.zeros((len(inputs), len(steps)), dtype=bool)
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start:start + batch_size]
        predictions = predict_at_steps(model, batch, steps, device, reading)
        for j, step in enumerate(steps):
            valid[start:start + len(batch), j] = batch_verify_nqueens(
                torch.from_numpy(batch), torch.from_numpy(predictions[step])
            ).numpy()
    return valid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--reading", choices=["cell", "row"], default="cell")
    parser.add_argument("--data-path", default=None)    # test set to use instead of the existing one in that checkpoint's config
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, config = load_model(args.checkpoint, device)
    data_path = args.data_path or config["data_paths"][0]
    training_steps = config["arch"]["halt_max_steps"]

    inputs, groups = load_test_set(data_path)
    valid = score(model, inputs, args.steps, args.batch_size, device, args.reading)

    # Table: one row per group, one column per step
    header = ["group", "puzzles"] + [f"step {s}" for s in args.steps]
    rows = [[name, int(mask.sum())] + [f"{rate:.3f}" for rate in valid[mask].mean(axis=0)] for name, mask in groups.items()]
    print(f"Fraction of valid boards on {data_path}, {args.reading} reading (trained with {training_steps} steps)\n")
    print("".join(f"{h:>16}" for h in header))
    for row in rows:
        print("".join(f"{str(v):>16}" for v in row))

    solved_then_lost = valid.any(axis=1) & ~valid[:, -1]
    print(f"\nSolved at some step: {valid.any(axis=1).mean():.3f}")
    print(f"Solved at some step but not at step {args.steps[-1]}: {solved_then_lost.mean():.3f}")

    # Save the table, the raw results and a plot next to the checkpoint
    out = f"{args.checkpoint}_analysis_{args.reading}_to_step_{args.steps[-1]}"
    if args.data_path:
        out += f"_on_{os.path.basename(os.path.normpath(args.data_path))}"
    with open(f"{out}.csv", "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)
    np.savez(f"{out}.npz", valid=valid, steps=np.array(args.steps), inputs=inputs)

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, mask in groups.items():
        ax.plot(args.steps, valid[mask].mean(axis=0), marker="o",
                linestyle="--" if name == "all" else "-", label=f"{name} (n={mask.sum()})")
    ax.axvline(training_steps, color="grey", linestyle=":", label="max training steps")
    ax.set_xscale("log", base=2)
    ax.set_xticks(args.steps, [str(s) for s in args.steps])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Supervision steps")
    ax.set_ylabel("Fraction of valid boards")
    ax.set_title(f"{os.path.basename(data_path)}, {args.reading} reading")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}.png", dpi=150)
    print(f"\nSaved {out}.csv, .npz and .png")


if __name__ == "__main__":
    main()
