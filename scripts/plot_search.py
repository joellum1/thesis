"""
Plots the fraction of solved puzzles against the recursion steps used per puzzle for every method.
Reads the results that analyse_nqueens and search_nqueens saved next to each checkpoint.

Usage:
    python -m scripts.plot_search
"""

import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUNS = {
    16: "Nqueens-16-ACT-torch/trm_nqueens16",
    24: "Nqueens-24-ACT-torch/trm_nqueens_24",
    30: "Nqueens-30-ACT-torch/trm_nqueens_30",
}

# label: (results files after the checkpoint name, columns to plot, colour, marker)
METHODS = {
    "greedy": (["_search_greedy"], ["greedy 4", "greedy 8", "greedy 16"], "#2a78d6", "o"),
    "beam, judge picks final board": (["_judge_search_beam_path_halt"], ["beam 2 by halt", "beam 4 by halt", "beam 8 by halt"], "#eb6834", "^"),
    "beam ranked by judge": (["_judge_search_beam_halt_score_halt"], ["beam 2", "beam 4"], "#1baf7a", "s"),
    "MCTS, exploration 1": (["_judge_search_mcts", "_judge_search_mcts_explore_1_to_256"], ["mcts 1", "mcts 4", "mcts 16", "mcts 64", "mcts 256"], "#eda100", "*"),
    "MCTS, exploration 2": (["_judge_search_mcts_explore_2", "_judge_search_mcts_explore_2_to_256"], ["mcts 16", "mcts 64", "mcts 256"], "#e87ba4", "h"),
}


def latest_checkpoint(folder):
    files = [f for f in glob.glob(os.path.join(folder, "step_*")) if re.fullmatch(r"step_\d+", os.path.basename(f))]
    return max(files, key=lambda f: int(f.rsplit("_", 1)[1]))


def load_points(checkpoint, files, columns):
    """(mean steps per puzzle, fraction solved, column) for each column found in the saved results."""
    points = {}
    for name in files:
        path = f"{checkpoint}{name}.npz"
        if not os.path.exists(path):
            print(f"  missing {path}")
            continue
        results = np.load(path)
        for column in columns:
            if f"valid {column}" in results:
                points[column] = (results[f"steps used {column}"].mean(), results[f"valid {column}"].mean(), column)
    return [points[column] for column in columns if column in points]


def recursion_points(checkpoint):
    """One model run for each number of steps, read with the row reading (for recursion)"""
    path = f"{checkpoint}_analysis_row_to_step_704.npz"
    if not os.path.exists(path):
        print(f"  missing {path}")
        return []
    results = np.load(path)
    return [(step, rate, f"step {step}") for step, rate in zip(results["steps"], results["valid"].mean(0))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", default="checkpoints")
    parser.add_argument("--out", default="search_vs_steps.png")
    args = parser.parse_args()

    fig, axes = plt.subplots(1, len(RUNS), figsize=(5 * len(RUNS), 4.5))
    for ax, (size, run) in zip(axes, RUNS.items()):
        checkpoint = latest_checkpoint(os.path.join(args.checkpoints, run))
        print(f"\nSize {size} ({checkpoint})")
        print(f"{'method':<32}{'column':>16}{'steps':>8}{'solved':>8}")

        lines = {"recursion only": (recursion_points(checkpoint), "#8a8a85", "x")}
        for label, (files, columns, colour, marker) in METHODS.items():
            lines[label] = (load_points(checkpoint, files, columns), colour, marker)

        for label, (points, colour, marker) in lines.items():
            if not points:
                continue
            steps, rates, columns = zip(*points)
            style = "--" if label == "recursion only" else "-"
            ax.plot(steps, rates, style, color=colour, marker=marker, markersize=6, linewidth=2, label=label)
            for step, rate, column in points:
                print(f"{label:<32}{column:>16}{step:>8.0f}{rate:>8.3f}")

        ax.set_xscale("log", base=2)
        ticks = [16, 32, 64, 128, 256, 512, 1024]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.set_ylim(0, 1)
        ax.set_xlabel("Recursion steps per puzzle")
        ax.set_ylabel("Fraction of puzzles solved")
        ax.set_title(f"{size}-queens")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(args.out, dpi=150)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
