"""Checks an N-Queens dataset. Run from the repo root:

    python -m dataset.verify_nqueens_dataset data/nqueens-8
"""
import os
import sys
import numpy as np
import torch

from evaluators.nqueens_utils import batch_verify_nqueens


def load(split, name):
    return np.load(os.path.join(sys.argv[1], split, f"all__{name}.npy"))


inputs_seen, labels_seen = {}, {}
for split in ("train", "test"):
    inputs, labels = load(split, "inputs"), load(split, "labels")
    valid = batch_verify_nqueens(torch.from_numpy(inputs), torch.from_numpy(labels))
    assert valid.all(), f"Found an invalid {split} label"

    inputs_seen[split] = {row.tobytes() for row in inputs}
    labels_seen[split] = {row.tobytes() for row in labels}
    multi = (load(split, "num_solutions") > 1).mean()
    print(f"{split}: {len(inputs)} examples, {len(inputs_seen[split])} inputs, "
          f"{len(labels_seen[split])} solutions, {multi:.1%} multi-solution")

print(f"Inputs in both splits: {len(inputs_seen['train'] & inputs_seen['test'])}")
print(f"Test solutions also in train: {len(labels_seen['train'] & labels_seen['test'])}/{len(labels_seen['test'])}")
