"""Summarize logged truncation step fractions for the exact runs in the figure."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def main():
    source = ROOT / "logdir/diagnostics/compare_cc_cq_20261108/scores.json"
    figure = json.loads(source.read_text())
    seeds = figure["seeds"]
    assert seeds == [1, 42, 100]
    labels = dict(zip(figure["methods"], figure["labels"]))
    eps_source = ROOT / "logdir/diagnostics/ve_wasser_candidates_20261106/scores.json"
    eps_figure = json.loads(eps_source.read_text())
    eps_methods = eps_figure["eps_methods"]
    assert eps_figure["seeds"] == seeds and len(eps_methods) == 4
    eps_labels = dict(zip(eps_figure["methods"], eps_figure["legend_labels"]))
    labels.update({method: eps_labels[method] for method in eps_methods})
    experiments = [
        (task, method, methods[method]) for task, methods in figure["tasks"].items() for method in figure["methods"]
    ]
    eps_tasks = ["finger_spin", "hopper_hop", "quadruped_run"]
    experiments += [
        (task, method, eps_figure["tasks"][task][method]) for task in eps_tasks for method in eps_methods
    ]
    runs, groups = [], []
    for task, method, result in experiments:
        assert [item["seed"] for item in result["sources"]] == seeds
        selected = []
        for item in result["sources"]:
            # Use the figure's provenance, never a wildcard over repeated runs.
            path = ROOT / item["file"]
            content = path.read_bytes()
            config = yaml.safe_load((path.parent / ".hydra/config.yaml").read_text())
            assert config["seed"] == item["seed"]
            assert config["env"]["task"] == f"dmc_{task}"
            assert not config.get("reconstruction", {}).get("enabled", False)
            horizon = config["model"]["imag_horizon"]
            assert horizon == 15
            bypass_prob = config["model"]["dynamic_trunc"].get("bypass_prob", 0.0)
            assert np.isclose(bypass_prob, 0.05 if method in eps_methods else 0.0)
            enabled = config["model"]["dynamic_trunc"]["enabled"]
            records = [json.loads(line) for line in content.decode().splitlines()]
            evaluations = [row for row in records if "episode/eval_score" in row]
            index = seeds.index(item["seed"])
            assert np.isclose(evaluations[-1]["episode/eval_score"], result["scores"][index], atol=1e-5)
            training = [row for row in records if "train/dynamic_trunc/keep_rate" in row]
            if enabled:
                assert training, path
                keep = np.array([row["train/dynamic_trunc/keep_rate"] for row in training])
                lengths = np.array([row["train/dynamic_trunc/effective_horizon"] for row in training])
                assert np.isfinite(keep).all() and np.isfinite(lengths).all()
                assert np.allclose(keep, lengths / horizon, rtol=1e-6, atol=1e-7)
                assert ((0 <= keep) & (keep <= 1)).all()
                drop = (1 - keep) * 100
                late = [i for i, row in enumerate(training) if 400000 <= row["step"] < 510000]
                values = {
                    "full_logged_drop_pct": float(drop.mean()),
                    "late_400k_to_510k_drop_pct": float(drop[late].mean()),
                    "final_logged_drop_pct": float(drop[-1]),
                    "mean_effective_horizon": float(lengths.mean()),
                    "logged_points": len(training),
                    "first_step": training[0]["step"],
                    "last_step": training[-1]["step"],
                }
            else:
                assert method == "dreamerv3_ens5_H15"
                values = {
                    "full_logged_drop_pct": 0.0,
                    "late_400k_to_510k_drop_pct": 0.0,
                    "final_logged_drop_pct": 0.0,
                    "mean_effective_horizon": float(horizon),
                    "logged_points": 0,
                    "first_step": None,
                    "last_step": None,
                }
            row = {
                "task": task,
                "method": method,
                "label": labels[method],
                "seed": item["seed"],
                "truncation_enabled": enabled,
                "bypass_prob": bypass_prob,
                "source": item["file"],
                "sha256": hashlib.sha256(content).hexdigest(),
                **values,
                "full_logged_keep_pct": 100 - values["full_logged_drop_pct"],
            }
            runs.append(row)
            selected.append(row)
        summary = {"task": task, "method": method, "label": labels[method]}
        for key in [
            "full_logged_drop_pct",
            "full_logged_keep_pct",
            "late_400k_to_510k_drop_pct",
            "final_logged_drop_pct",
            "mean_effective_horizon",
        ]:
            values = [row[key] for row in selected]
            summary[key + "_mean_across_seeds"] = float(np.mean(values))
            summary[key + "_sample_sd_across_seeds"] = float(np.std(values, ddof=1))
        groups.append(summary)
        print(
            task,
            labels[method],
            f'full={summary["full_logged_drop_pct_mean_across_seeds"]:.4f}%',
            f'late={summary["late_400k_to_510k_drop_pct_mean_across_seeds"]:.4f}%',
            f'final={summary["final_logged_drop_pct_mean_across_seeds"]:.4f}%',
        )
    payload = {
        "figure": "figures/compare C-C and C-Q.png",
        "provenance": str(source.relative_to(ROOT)),
        "additional_figure": "figures/VE_wasser_candidates.png",
        "additional_provenance": str(eps_source.relative_to(ROOT)),
        "eps_methods": eps_methods,
        "eps_tasks": eps_tasks,
        "seeds": seeds,
        "definition": "100 * (1 - train/dynamic_trunc/keep_rate)",
        "aggregation": "Mean across logged training points within each seed, then equal mean across seeds.",
        "eps_policy": "Use actual logged keep_rate after trajectory bypass; eps0.05 is not subtracted from the truncation fraction.",
        "baseline_policy": "Truncation disabled; exactly zero by configuration, no keep_rate log required.",
        "limitation": "Logged-update average, not every optimizer update; trajectory trigger fraction is not logged.",
        "runs": runs,
        "groups": groups,
    }
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    for filename, rows in [("per_seed.csv", runs), ("seed_averages.csv", groups)]:
        with (OUT / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    assert len(runs) == 84 and len(groups) == 28


if __name__ == "__main__":
    main()
