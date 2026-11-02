"""
N-Queens Hard Dataset Builder

Generate a harder N-Queens completion dataset:
- every puzzle has exactly one solution
- train and test share no solutions (counting rotations and reflections as the same)
- each puzzle gets a difficulty score

Usage:    
    python dataset/build_nqueens_hard_dataset.py --n 24 --output-dir data/nqueens-hard-24
"""
import os
import json
import numpy as np

from argdantic import ArgParser
from pydantic import BaseModel
from tqdm import tqdm

from build_nqueens_dataset import create_split
from common import dihedral_transform, Token


cli = ArgParser()


class DataProcessConfig(BaseModel):
    output_dir: str = "data/nqueens-hard-24"
    n: int = 24
    num_train: int = 1000
    num_test: int = 1000
    seed: int = 42


def legal_columns(n, queens, row):
    """Columns in 'row' that are not attacked. 'queens' maps row to column."""
    attacked = set()
    for r, c in queens.items():
        distance = abs(row - r)
        attacked.update([c, c - distance, c + distance])
    return [c for c in range(n) if c not in attacked]


def solve(n, clues, max_solutions=1, shuffle=False, max_nodes=100_000):
    """
    Backtracking search that always fills the row with the fewest legal columns next.
    Returns (solutions, number of dead ends, whether the search finished within max_nodes).
    """
    solutions = []
    dead_ends = 0
    nodes = 0

    def search(queens):
        nonlocal dead_ends, nodes
        nodes += 1
        if len(queens) == n:
            solutions.append(dict(queens))
            return

        best_row, best_columns = None, None
        for row in range(n):
            if row not in queens:
                columns = legal_columns(n, queens, row)
                if len(columns) == 0:
                    dead_ends += 1
                    return
                if best_row is None or len(columns) < len(best_columns):
                    best_row, best_columns = row, columns

        if shuffle:
            np.random.shuffle(best_columns)
        for column in best_columns:
            queens[best_row] = column
            search(queens)
            del queens[best_row]
            if len(solutions) >= max_solutions or nodes > max_nodes:
                return

    search(dict(clues))
    return solutions, dead_ends, nodes <= max_nodes


def random_solution(n):
    while True:
        solutions, _, _ = solve(n, {}, shuffle=True)
        if solutions:
            return solutions[0]


def remove_while_unique(n, queens):
    """Try removing each queen in random order, keeping the removal if the puzzle still has one solution."""
    clues = dict(queens)
    for row in np.random.permutation(n).tolist():
        column = clues.pop(row)
        solutions, _, finished = solve(n, clues, max_solutions=2)
        if len(solutions) != 1 or not finished:
            clues[row] = column
    return clues


def to_board(n, queens):
    board = np.zeros((n, n), dtype=np.uint8)
    for row, column in queens.items():
        board[row, column] = 1
    return board


def symmetry_key(board):
    """Same value for every rotation and reflection of a board."""
    return min(dihedral_transform(board, t).tobytes() for t in range(8))


def make_puzzles(n, num_puzzles, num_symmetries, seen):
    """Returns (input board, label board, number of solutions) in the format create_split expects."""
    items = []
    for _ in tqdm(range(num_puzzles)):
        while True:
            queens = random_solution(n)
            label_board = to_board(n, queens)
            key = symmetry_key(label_board)
            if key not in seen:
                break
        seen.add(key)

        input_board = to_board(n, remove_while_unique(n, queens))
        for t in range(num_symmetries):
            items.append((dihedral_transform(input_board, t), dihedral_transform(label_board, t), 1))
    return items


def save_difficulty(split_name, n, output_dir):
    """Adds the solver's dead-end count for each saved puzzle. Read from the saved file because create_split shuffles."""
    inputs = np.load(os.path.join(output_dir, split_name, "all__inputs.npy")).reshape(-1, n, n)
    difficulty = []
    for board in tqdm(inputs, desc="Measuring difficulty"):
        rows, columns = np.nonzero(board == Token.QUEEN)
        _, dead_ends, _ = solve(n, dict(zip(rows.tolist(), columns.tolist())))
        difficulty.append(dead_ends)
    np.save(os.path.join(output_dir, split_name, "all__difficulty.npy"), np.array(difficulty))

    bins = np.histogram(difficulty, bins=[0, 1, 10, 100, 1000, 10**9])[0]
    print(f"{split_name} dead ends | 0: {bins[0]}, 1-9: {bins[1]}, 10-99: {bins[2]}, 100-999: {bins[3]}, 1000+: {bins[4]}")


@cli.command(singleton=True)
def preprocess_data(config: DataProcessConfig):
    np.random.seed(config.seed)
    seen = set()  # Shared, so test solutions never appear in training

    for split_name, num_puzzles, num_symmetries in (("train", config.num_train, 8), ("test", config.num_test, 1)):
        items = make_puzzles(config.n, num_puzzles, num_symmetries, seen)
        create_split(split_name, items, config.n, config.output_dir, multi_sol_ratio=None)
        save_difficulty(split_name, config.n, config.output_dir)

    with open(os.path.join(config.output_dir, "identifiers.json"), "w") as f:
        json.dump(["<blank>"], f)


if __name__ == "__main__":
    cli()
