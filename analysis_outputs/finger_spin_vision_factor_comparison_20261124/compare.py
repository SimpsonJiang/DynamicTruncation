"""Conditional comparisons of eight completed finger-spin vision groups."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "logdir/diagnostics/dmc_vision_finger_spin_20261124/scores.json"
PLOTS = {
    "cc_vs_cq": [
        ("adv-off · ε=0", "CC adv-off", "CQ adv-off"),
        ("adv-pos · ε=0", "CC adv-pos", "CQ adv-pos"),
        ("adv-off · ε=0.05", "CC eps0.05 adv-off", "CQ eps0.05 adv-off"),
        ("adv-pos · ε=0.05", "CC eps0.05 adv-pos", "CQ eps0.05 adv-pos"),
    ],
    "adv_off_vs_pos": [
        ("CC · ε=0", "CC adv-off", "CC adv-pos"),
        ("CC · ε=0.05", "CC eps0.05 adv-off", "CC eps0.05 adv-pos"),
        ("CQ · ε=0", "CQ adv-off", "CQ adv-pos"),
        ("CQ · ε=0.05", "CQ eps0.05 adv-off", "CQ eps0.05 adv-pos"),
    ],
    "epsilon_0_vs_005": [
        ("CC · adv-off", "CC adv-off", "CC eps0.05 adv-off"),
        ("CC · adv-pos", "CC adv-pos", "CC eps0.05 adv-pos"),
        ("CQ · adv-off", "CQ adv-off", "CQ eps0.05 adv-off"),
        ("CQ · adv-pos", "CQ adv-pos", "CQ eps0.05 adv-pos"),
    ],
}


def render(groups, panels, filename, title):
    assert len(panels) == 4
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.12, top=0.85, wspace=0.17, hspace=0.33)
    fig.suptitle(title, fontsize=20, fontweight="bold", color="#172B4D", y=0.97)
    fig.text(0.5, 0.925, "finger_spin vision · H=15 · Seeds 0 / 100 / 200 · Mean ± seed SD · No smoothing",
             ha="center", color="#64748B", fontsize=11)
    for ax, (condition, first, second) in zip(axes.ravel(), panels):
        for name, color, linestyle, marker in zip([first, second], ["#0072B2", "#E69F00"], ["--", "-"], ["o", "s"]):
            group = groups[name]
            x = np.asarray(group["steps"])
            y = np.asarray(group["mean_curve"])
            sd = np.asarray(group["std_curve"])
            ax.fill_between(x, y - sd, y + sd, color=color, alpha=0.12, linewidth=0)
            ax.plot(x, y, color=color, linestyle=linestyle, linewidth=2.2, marker=marker,
                    markevery=20, markersize=4, label=name)
        ax.set_title(condition, fontsize=13, fontweight="bold", pad=13)
        ax.text(0.03, 0.965, f'Final means: {groups[first]["final_mean"]:.2f} vs {groups[second]["final_mean"]:.2f}',
                transform=ax.transAxes, va="top", fontsize=10, color="#475569")
        ax.set_xlim(0, 1000000)
        ax.set_ylim(0, 1100)
        ax.xaxis.set_major_locator(MultipleLocator(200000))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1e6:.1f}"))
        ax.set_xlabel("Environment steps (M)")
        ax.grid(True, color="#E2E8F0", linewidth=0.8)
        ax.legend(loc="lower right", frameon=False, fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel("Eval score")
    fig.text(0.5, 0.045, "Shading: population seed SD (ddof=0), matching the source figure. Final evaluation: 1M steps.",
             ha="center", color="#64748B", fontsize=10)
    fig.savefig(OUT / filename, dpi=180)
    plt.close(fig)


def main():
    data = json.loads(SOURCE.read_text())
    groups = {group["label"]: group for group in data["groups"] if group["label"] not in ["baseline", "CC, raw32"]}
    assert len(groups) == 8 and data["seeds"] == [0, 100, 200]
    summaries = []
    for name, group in groups.items():
        values = np.asarray(group["scores_by_seed"])
        steps = np.asarray(group["steps"])
        assert values.shape == (3, 101) and steps[-1] == 1000000
        auc = np.trapz(values, steps, axis=1) / (steps[-1] - steps[0])
        tail = values[:, -5:].mean(axis=1)
        summaries.append({"method": name, "final_mean": group["final_mean"], "final_sample_sd": group["final_std_sample"],
                          "seed0": group["final_scores"][0], "seed100": group["final_scores"][1], "seed200": group["final_scores"][2],
                          "normalized_eval_auc": float(auc.mean()), "last5_eval_mean": float(tail.mean())})
    comparisons = []
    for factor, panels in PLOTS.items():
        for condition, first, second in panels:
            a, b = np.asarray(groups[first]["final_scores"]), np.asarray(groups[second]["final_scores"])
            delta = b - a
            comparisons.append({"factor": factor, "condition": condition, "first": first, "second": second,
                                "first_mean": float(a.mean()), "second_mean": float(b.mean()),
                                "second_minus_first": float(delta.mean()), "relative_change_pct": float(100 * (b.mean() / a.mean() - 1)),
                                "seed0_delta": float(delta[0]), "seed100_delta": float(delta[1]), "seed200_delta": float(delta[2]),
                                "second_better_seed_count": int((delta > 0).sum())})
    payload = {"scope": "Eight non-baseline/non-raw32 groups; complete CC/CQ × adv-off/pos × epsilon0/0.05 comparison", "seeds": data["seeds"],
               "source": str(SOURCE.relative_to(ROOT)), "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
               "performance": summaries, "comparisons": comparisons,
               "missing_cells": [],
               "limitations": ["Three seeds; descriptive comparisons, no significance claim", "Named seed matching does not guarantee identical random-number streams", "CC uses five categorical heads; CQ uses one categorical and one quantile member", "Saved controls align, but exact imported training source is not archived"]}
    (OUT / "comparison.json").write_text(json.dumps(payload, indent=2) + "\n")
    for filename, rows in [("performance.csv", summaries), ("paired_seed_differences.csv", comparisons)]:
        with (OUT / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    render(groups, PLOTS["cc_vs_cq"], "cc_vs_cq.png", "CC vs CQ at ε=0 / ε=0.05")
    render(groups, PLOTS["adv_off_vs_pos"], "adv_off_vs_pos.png", "Advantage off vs positive-only")
    render(groups, PLOTS["epsilon_0_vs_005"], "epsilon_0_vs_005.png", "CC / CQ: ε=0 vs ε=0.05")
    print(json.dumps(payload["performance"], indent=2))


if __name__ == "__main__":
    main()
