"""Historical comparisons; exact local evals, no smoothing or causal attribution."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

OUT = Path(__file__).resolve().parent


def main():
    runs = json.loads((OUT / "evidence.json").read_text())["runs"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.right": False, "axes.spines.top": False})
    fig, axes = plt.subplots(3, 3, figsize=(18, 13), sharex=True)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.10, hspace=0.32, wspace=0.22)
    fig.suptitle("Evaluation with and without reconstruction", fontsize=21, fontweight="bold", y=0.98)
    fig.text(0.5, 0.945, "DMC proprio  ·  H=15  ·  Seeds 1 / 42 / 100  ·  Mean ± sample SD  ·  No smoothing", ha="center", color="#475569")
    styles = [("", "#0072B2", "--", "Historical truncation-only"), (" +rec", "#E69F00", "-", "1120 reconstruction")]
    fig.legend(handles=[Line2D([0], [0], color=color, linestyle=style, lw=2.3, label=label)
                        for _, color, style, label in styles], loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=2, frameon=False)
    for row, task in enumerate(["finger_spin", "hopper_hop", "quadruped_run"]):
        for col, group in enumerate(["CC off", "CQ off", "CQ pos"]):
            ax = axes[row, col]
            for suffix, color, style, label in styles:
                selected = [run for run in runs if run["label"] == group + suffix and run["task"] == task]
                selected.sort(key=lambda run: run["seed"])
                values = np.asarray([run["eval_curve"]["scores"] for run in selected])
                # Plot at the mean actual eval step; seed step offsets are <=30.
                steps = np.asarray([run["eval_curve"]["steps"] for run in selected]).mean(axis=0)
                mean, std = values.mean(axis=0), values.std(axis=0, ddof=1)
                ax.fill_between(steps, mean - std, mean + std, color=color, alpha=0.10, linewidth=0)
                ax.plot(steps, mean, color=color, linestyle=style, linewidth=2.2)
            ax.axvline(100000, color="#94A3B8", linestyle=":", lw=1)
            ax.set_xlim(0, 500032)
            ax.set_ylim(bottom=0)
            ax.set_title(f"{task} · {group}", fontsize=12, fontweight="bold")
            ax.grid(True, alpha=0.16)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:.0f}k"))
            if col == 0:
                ax.set_ylabel("Eval score")
            if row == 2:
                ax.set_xlabel("Environment steps")
    fig.text(0.5, 0.045, "Dotted line: 100k reconstruction warmup. Historical and 1120 runs are not a controlled same-version ablation.", ha="center", color="#64748B")
    fig.savefig(OUT / "evaluation_comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
