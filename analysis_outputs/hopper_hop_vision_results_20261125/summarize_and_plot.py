"""Hopper vision eval curves and seed-averaged retention statistics."""

import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
TASK = "hopper_hop"
ORDER = ["baseline", "CC, raw32", "CC adv-off", "CC adv-pos", "CC eps0.05 adv-off", "CC eps0.05 adv-pos",
         "CQ adv-off", "CQ adv-pos", "CQ eps0.05 adv-off", "CQ eps0.05 adv-pos"]


def main():
    helper = ROOT / "logdir/diagnostics/dmc_vision_finger_spin_20261124/plot_eval.py"
    spec = importlib.util.spec_from_file_location("vision_eval_reader", helper)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    data = [reader.load_group(group, task=TASK) for group in reader.GROUPS]
    assert len(data) == 10 and reader.SEEDS == [0, 100, 200]
    assert all(group["steps"] == data[0]["steps"] for group in data)
    group_map = {group["label"]: group for group in data}
    assert set(group_map) == set(ORDER)
    evaluations, retention, per_seed = [], [], []
    for label in ORDER:
        group = group_map[label]
        seed_retention = []
        for index, source in enumerate(group["sources"]):
            path = ROOT / source["file"]
            raw = path.read_bytes()
            assert hashlib.sha256(raw).hexdigest() == source["sha256"]
            config = yaml.safe_load((path.parent / ".hydra/config.yaml").read_text())
            records = [json.loads(line) for line in raw.decode().splitlines()]
            training = [row for row in records if "train/dynamic_trunc/keep_rate" in row]
            if config["model"]["dynamic_trunc"]["enabled"]:
                assert len(training) == 201, (path, len(training))
                keep = np.asarray([row["train/dynamic_trunc/keep_rate"] for row in training])
                horizon = np.asarray([row["train/dynamic_trunc/effective_horizon"] for row in training])
                assert np.isfinite(keep).all() and np.allclose(keep, horizon / 15, rtol=1e-6, atol=1e-7)
                mean_keep, mean_horizon = float(keep.mean() * 100), float(horizon.mean())
            else:
                assert label == "baseline"
                mean_keep, mean_horizon = 100.0, 15.0
            item = {"method": label, "seed": source["seed"], "final_eval": group["final_scores"][index],
                    "keep_rate_pct": mean_keep, "mean_retained_steps": mean_horizon,
                    "logged_training_points": len(training), "source": source["file"], "sha256": source["sha256"]}
            per_seed.append(item)
            seed_retention.append(item)
        evaluations.append({"method": label, "epsilon": group["actual_bypass_prob"],
                            "seed0": group["final_scores"][0], "seed100": group["final_scores"][1], "seed200": group["final_scores"][2],
                            "final_eval_mean": group["final_mean"], "final_eval_std_ddof0": group["final_std_population"],
                            "final_eval_sample_sd_ddof1": group["final_std_sample"]})
        mean_keep = float(np.mean([row["keep_rate_pct"] for row in seed_retention]))
        mean_horizon = float(np.mean([row["mean_retained_steps"] for row in seed_retention]))
        assert np.isclose(mean_horizon, 15 * mean_keep / 100)
        retention.append({"method": label, "keep_rate_pct": mean_keep, "mean_retained_steps": mean_horizon,
                          "seed_sample_sd_keep_rate_pct": float(np.std([row["keep_rate_pct"] for row in seed_retention], ddof=1)),
                          "seed_sample_sd_retained_steps": float(np.std([row["mean_retained_steps"] for row in seed_retention], ddof=1))})
        print(f'{label}: eval={group["final_mean"]:.2f} ± {group["final_std_population"]:.2f}; keep={mean_keep:.2f}%; retained={mean_horizon:.2f}')
    for filename, rows in [("eval_results.csv", evaluations), ("keep_rate_summary.csv", retention), ("per_seed.csv", per_seed)]:
        with (OUT / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    payload = {"task": TASK, "modality": "vision", "seeds": reader.SEEDS, "horizon": 15,
               "training_budget": 1010000, "final_eval_step": 1000000,
               "eval_std_definition": "Population seed SD (ddof=0), matching finger_spin vision plots and tables.",
               "retention_aggregation": "Mean of each seed's full logged training keep_rate, then equal mean of three seeds. Actual post-bypass mask; bootstrap state excluded.",
               "groups": data, "eval_results": evaluations, "retention": retention, "per_seed": per_seed}
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.labelcolor": "#334155", "xtick.color": "#475569",
                         "ytick.color": "#475569", "savefig.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(20, 11))
    fig.subplots_adjust(left=0.075, right=0.965, bottom=0.17, top=0.77)
    fig.suptitle("DMC Hopper Hop (vision) — Evaluation learning curves (H=15)",
                 fontsize=22, fontweight="bold", color="#172B4D", y=0.975)
    fig.text(0.5, 0.927, "Seeds 0 / 100 / 200  ·  Mean ± SD  ·  No smoothing", ha="center", color="#64748B")
    peak = max(max(np.asarray(group["mean_curve"]) + np.asarray(group["std_curve"])) for group in data)
    handles = []
    for group, color, linestyle, marker in zip(data, reader.COLORS, reader.LINESTYLES, reader.MARKERS):
        x = np.asarray(group["steps"])
        mean, std = np.asarray(group["mean_curve"]), np.asarray(group["std_curve"])
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.045, linewidth=0)
        ax.plot(x, mean, color=color, linestyle=linestyle, linewidth=2.35, marker=marker,
                markevery=10, markersize=4.5, markeredgecolor="white", markeredgewidth=0.55,
                label=group["label"], zorder=3)
        ax.scatter(x[-1], mean[-1], marker=marker, color=color, edgecolor="white", s=40, linewidth=0.7, zorder=4)
        handles.append(Line2D([0], [0], color=color, linestyle=linestyle, marker=marker, lw=2.5,
                              markersize=5, label=group["label"]))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.885), ncol=5,
               frameon=False, fontsize=11, handlelength=3.5, columnspacing=2.0, labelspacing=1.1)
    occupied_y = -float("inf")
    gap = max(12, peak * 0.026)
    for index in sorted(range(len(data)), key=lambda i: data[i]["final_mean"]):
        score = data[index]["final_mean"]
        label_y = max(score, occupied_y + gap)
        occupied_y = label_y
        ax.annotate(f"{score:.1f}", xy=(1000000, score), xytext=(1017000, label_y),
                    color=reader.COLORS[index], fontsize=11, fontweight="bold", va="center",
                    arrowprops={"arrowstyle": "-", "color": reader.COLORS[index], "linewidth": 0.8}, annotation_clip=False)
    ax.set_xlim(0, 1070000)
    ax.set_ylim(0, max(peak, occupied_y) * 1.08)
    ax.xaxis.set_major_locator(MultipleLocator(200000))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1e6:.1f}"))
    ax.set_xlabel("Environment steps (M)", labelpad=10)
    ax.set_ylabel("Eval score (mean ± SD over 3 seeds)", labelpad=10)
    ax.grid(True, color="#E2E8F0", linewidth=0.85)
    ax.set_axisbelow(True)
    fig.text(0.5, 0.065, "Shading: seed SD (ddof=0). Markers: every 10 evaluations. All eps groups use actual bypass probability 0.05.",
             ha="center", fontsize=10.5, color="#64748B")
    fig.text(0.5, 0.035, "Each evaluation averages 10 episodes; final scores shown at 1,000,000 environment steps.",
             ha="center", fontsize=10.5, color="#64748B")
    draft = OUT / "eval_hopper_hop_vision_preview.png"
    fig.savefig(draft, dpi=220)
    plt.close(fig)
    print(draft)


if __name__ == "__main__":
    main()
