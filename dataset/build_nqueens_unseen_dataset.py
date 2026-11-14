"""
Builds a new test set for an existing N-Queens dataset but with no solution that is already in its train 
or test set (assuming rotations and reflections are the same)

Usage:
    python dataset/build_nqueens_unseen_dataset.py --data-dir data/nqueens-30 --output-dir data/nqueens-30-unseen
"""
import os
import json
import numpy as np

from argdantic import ArgParser
from pydantic import BaseModel

from build_nqueens_dataset import create_split
from build_nqueens_hard_dataset import make_puzzles, save_difficulty, symmetry_key
from common import Token


cli = ArgParser()


class DataProcessConfig(BaseModel):
    data_dir: str = "data/nqueens-30"
    output_dir: str = "data/nqueens-30-unseen"
    num_test: int = 1000
    seed: int = 2026


@cli.command(singleton=True)
def preprocess_data(config: DataProcessConfig):
    np.random.seed(config.seed)

    # Every solution already used for training or testing
    seen = set()
    for split_name in ("train", "test"):
        labels = np.load(os.path.join(config.data_dir, split_name, "all__labels.npy"))
        n = int(labels.shape[1] ** 0.5)
        for label in labels:
            seen.add(symmetry_key((label.reshape(n, n) == Token.QUEEN).astype(np.uint8)))
    print(f"{len(seen)} solutions already used in {config.data_dir}")

    items = make_puzzles(n, config.num_test, 1, seen)
    create_split("test", items, n, config.output_dir, multi_sol_ratio=None)
    save_difficulty("test", n, config.output_dir)

    with open(os.path.join(config.output_dir, "identifiers.json"), "w") as f:
        json.dump(["<blank>"], f)


if __name__ == "__main__":
    cli()
