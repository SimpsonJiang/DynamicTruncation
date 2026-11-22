"""Derive bounded diagnostic summaries from extracted local evidence."""

from collections import Counter
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def main():
    rows = json.loads((OUT / "evidence.json").read_text())["runs"]
    findings = {"tasks": {}, "comparisons": [], "source_precision": {}}
    findings["source_precision"] = {
        "runs": len(rows), "scalar_records": sum(row["tensorboard_receipt"]["scalar_records"] for row in rows),
        "max_tb_json_abs_difference_selected_scalars": max(row["tensorboard_json_max_abs_difference"] for row in rows),
        "nonfinite_selected_metric_points": sum(metric["nonfinite"] for row in rows for metric in row["metrics"].values()),
    }
    for task in ["finger_spin", "hopper_hop", "quadruped_run"]:
        selected = [row for row in rows if row["is_rec"] and row["task"] == task]
        final = [row["reconstruction"] for row in selected]
        attempts = sum(row["reconstruction/restore_attempts"] for row in final)
        rejected = sum(row.get("reconstruction/rejected_restores", 0) for row in final)
        ratio, depths, names = [], [], Counter()
        examples = []
        for row in selected:
            path = ROOT / row["run"] / "reconstruction_rejections.jsonl"
            if not path.exists():
                continue
            for line_number, line in enumerate(path.open(), 1):
                event = json.loads(line)
                if event.get("reason") != "penetration" or event.get("phase") != "restore":
                    continue
                names[" / ".join(event.get("geom_names", []))] += 1
                depths.append(event["depth"])
                ratio.append(event["depth"] / event["threshold"])
                examples.append({"file": str(path.relative_to(ROOT)), "line": line_number, **event})
        def metric_mean(tag, phase="late"):
            values = [row["metrics"][tag][phase]["mean"] for row in selected if tag in row["metrics"] and phase in row["metrics"][tag]]
            return float(np.mean(values)) if values else None
        findings["tasks"][task] = {
            "restore_attempts": attempts, "rejected_at_restore": rejected,
            "rejected_restore_pct": 100 * rejected / attempts,
            "mean_reconstruction_interaction_pct": float(np.mean([row["reconstruction/interaction_fraction"] for row in final])) * 100,
            "late_mean_batch_reconstruction_pct": metric_mean("train/reconstruction/batch_valid_fraction") * 100,
            "ordinary_guard_false_reject_pct_range": [100 * min(row["reconstruction/guard_false_reject_rate"] for row in final),
                                                     100 * max(row["reconstruction/guard_false_reject_rate"] for row in final)],
            "normalized_physics_train_loss_pre": metric_mean("train/loss/physics", "pre"),
            "normalized_physics_train_loss_late": metric_mean("train/loss/physics"),
            "restore_penetration_depth_median_m": float(np.median(depths)),
            "restore_penetration_depth_p90_m": float(np.quantile(depths, 0.9)),
            "restore_penetration_threshold_ratio_median": float(np.median(ratio)),
            "common_geometry_pairs": names.most_common(5),
            "large_penetration_examples": sorted(examples, key=lambda e: e["depth"], reverse=True)[:3],
            "all_grad_to_wm_false": all(not row["config"]["model"]["physics_decoder"]["grad_to_wm"] for row in selected),
        }
    for label in ["CC off", "CQ off", "CQ pos"]:
        for task in ["finger_spin", "hopper_hop", "quadruped_run"]:
            before = [row for row in rows if row["label"] == label and row["task"] == task]
            after = [row for row in rows if row["label"] == label + " +rec" and row["task"] == task]
            item = {"reference": label, "task": task,
                    "reference_final_mean": float(np.mean([row["final_eval"] for row in before])),
                    "reconstruction_final_mean": float(np.mean([row["final_eval"] for row in after]))}
            item["final_change_pct"] = 100 * (item["reconstruction_final_mean"] / item["reference_final_mean"] - 1)
            for step in [100000, 200000, 300000, 400000, 500000]:
                scores = []
                for group in [before, after]:
                    vals = []
                    for row in group:
                        curve = row["eval_curve"]
                        index = int(np.argmin(np.abs(np.asarray(curve["steps"]) - step)))
                        assert abs(curve["steps"][index] - step) < 32
                        vals.append(curve["scores"][index])
                    scores.append(float(np.mean(vals)))
                item[str(step)] = {"reference": scores[0], "rec": scores[1]}
            for tag in ["train/action_entropy", "train/val", "train/rew", "train/loss/dyn", "train/loss/rew", "train/loss/value", "train/loss/repval"]:
                item[tag] = {"reference_late_mean": float(np.mean([row["metrics"][tag]["late"]["mean"] for row in before])),
                             "rec_late_mean": float(np.mean([row["metrics"][tag]["late"]["mean"] for row in after]))}
            # Compare invariant experimental controls, while preserving full configs
            # in evidence.json. Source-version differences are not controlled.
            checks = {"budget": ("env", "steps"), "action_repeat": ("env", "action_repeat"),
                      "train_ratio": ("env", "train_ratio"), "eval_episodes": ("env", "eval_episode_num"),
                      "horizon": ("model", "imag_horizon"), "distance_space": ("model", "distance_space"),
                      "ensemble_type": ("model", "value_ensemble_type"), "advantage_mode": ("model", "dynamic_trunc", "advantage", "mode")}
            differences = {}
            def get(config, keys):
                for key in keys:
                    if not isinstance(config, dict):
                        return None
                    config = config.get(key)
                return config
            for name, keys in checks.items():
                old = [get(row["config"], keys) for row in before]
                new = [get(row["config"], keys) for row in after]
                if old != new:
                    differences[name] = {"reference": old, "rec": new}
            item["saved_control_differences"] = differences
            findings["comparisons"].append(item)
    (OUT / "findings.json").write_text(json.dumps(findings, indent=2) + "\n")
    print(json.dumps({"source_precision": findings["source_precision"], "tasks": {
        task: {key: value for key, value in entry.items() if key not in ["large_penetration_examples", "common_geometry_pairs"]}
        for task, entry in findings["tasks"].items()}}, indent=2))
    for row in findings["comparisons"]:
        print(row["reference"], row["task"], "100k", row["100000"], "final change", row["final_change_pct"], "controls", row["saved_control_differences"])


if __name__ == "__main__":
    main()
