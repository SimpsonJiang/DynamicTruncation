"""Inspect scalar TensorBoard events and exact JSON logs without running a model."""

import csv
import json
from pathlib import Path
import struct

import numpy as np
from tensorboard.compat.proto import event_pb2
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
TASKS = ["finger_spin", "hopper_hop", "quadruped_run"]
SEEDS = [1, 42, 100]
RECON = {
    "CC off +rec": "CC_recon_wasser_symlog_advoff_f64_H15",
    "CC pos +rec": "CC_recon_wasser_symlog_advpositive_only_f64_H15",
    "CQ off +rec": "CQ_wasser_symlog_advoff_f64_H15",
    "CQ pos +rec": "CQ_wasser_symlog_advpositive_only_f64_H15",
}
REFERENCES = {
    "CC off": ("VE_wasser_symlog_f64_H15", "1104"),
    "CQ off": ("CQ_wasser_symlog_advoff_f64_H15", "1106"),
    "CQ pos": ("CQ_wasser_symlog_advpositive_only_f64_H15", "1105"),
}
SCALAR_TAGS = [
    "episode/eval_score", "episode/score", "reconstruction_episode/score", "reconstruction_episode/length",
    "train/loss/physics", "train/loss/dyn", "train/loss/rep", "train/loss/rew", "train/loss/con",
    "train/loss/value", "train/loss/repval", "train/loss/policy", "train/action_entropy",
    "train/dyn_entropy", "train/rep_entropy", "train/opt/grad_scale", "train/opt/updates",
    "train/ret_005", "train/ret_095", "train/rew", "train/val", "train/tar",
    "train/value_ensemble_std", "train/value_ensemble_std_replay", "train/ret_replay_mean",
    "train/dynamic_trunc/keep_rate", "train/dynamic_trunc/effective_horizon",
    "train/dynamic_trunc/positive_adv_drop_fraction", "train/dynamic_trunc/negative_adv_drop_fraction",
    "train/dynamic_trunc/raw_effective_horizon", "train/dynamic_trunc/adv_scale",
    "train/reconstruction/interaction_fraction", "train/reconstruction/batch_valid_fraction",
    "train/reconstruction/guard_ready", "train/reconstruction/committed_branches",
    "train/reconstruction/rejected_restores", "train/reconstruction/restore_attempts",
    "train/reconstruction/candidate/count", "train/reconstruction/candidate/nearest_cosine",
]


def read_tensorboard(run):
    values, all_tags = {}, set()
    skipped_media, scalar_records = 0, 0
    files = sorted(run.glob("events.out.tfevents.*"))
    assert files, run
    for path in files:
        with path.open("rb") as handle:
            while header := handle.read(8):
                assert len(header) == 8, (path, "incomplete record header")
                length = struct.unpack("<Q", header)[0]
                assert len(handle.read(4)) == 4
                if length > 256 * 1024:
                    handle.seek(length + 4, 1)
                    skipped_media += 1
                    continue
                payload = handle.read(length)
                assert len(payload) == length and len(handle.read(4)) == 4, path
                event = event_pb2.Event.FromString(payload)
                for value in event.summary.value:
                    if value.HasField("simple_value"):
                        scalar = float(value.simple_value)
                    elif value.HasField("tensor") and len(value.tensor.tensor_shape.dim) == 0:
                        tensor = value.tensor
                        if tensor.float_val:
                            scalar = float(tensor.float_val[0])
                        elif tensor.double_val:
                            scalar = float(tensor.double_val[0])
                        elif tensor.tensor_content and tensor.dtype in (1, 2):
                            scalar = float(np.frombuffer(tensor.tensor_content, dtype="<f4" if tensor.dtype == 1 else "<f8")[0])
                        else:
                            continue
                    else:
                        continue
                    scalar_records += 1
                    all_tags.add(value.tag)
                    if value.tag in SCALAR_TAGS or value.tag.startswith("train/imag_wasser/step_"):
                        values.setdefault(value.tag, []).append((int(event.step), scalar, float(event.wall_time)))
    # Keep the last emitted point on duplicate steps, retaining source precision.
    for tag, rows in values.items():
        points = {step: (step, value, wall) for step, value, wall in rows}
        values[tag] = [points[step] for step in sorted(points)]
    return values, {"files": [str(path.relative_to(ROOT)) for path in files],
                    "scalar_records": scalar_records, "skipped_media_records": skipped_media,
                    "all_scalar_tags": sorted(all_tags)}


def series_stats(values):
    stats = {}
    for tag, rows in values.items():
        stats[tag] = {"points": len(rows), "nonfinite": sum(not np.isfinite(v) for _, v, _ in rows)}
        for label, lower, upper in [("pre", 20000, 100000), ("middle", 100000, 300000),
                                    ("late", 400000, 510032)]:
            selected = [v for step, v, _ in rows if lower <= step < upper and np.isfinite(v)]
            if selected:
                stats[tag][label] = {"mean": float(np.mean(selected)), "median": float(np.median(selected)),
                                     "min": float(np.min(selected)), "max": float(np.max(selected))}
        stats[tag]["last"] = {"step": rows[-1][0], "value": rows[-1][1]}
    return stats


def main():
    results, all_series, flat = [], {}, []
    specifications = [(label, directory, "1120", True) for label, directory in RECON.items()]
    specifications += [(label, directory, date, False) for label, (directory, date) in REFERENCES.items()]
    for label, directory, date, is_rec in specifications:
        for task in TASKS:
            for seed in SEEDS:
                run = ROOT / "logdir" / directory / f"dmc_{task}_proprio_s{seed}_{date}"
                config = yaml.safe_load((run / ".hydra/config.yaml").read_text())
                assert config["seed"] == seed and config["env"]["task"] == f"dmc_{task}"
                assert bool(config.get("reconstruction", {}).get("enabled", False)) == is_rec
                assert (run / "latest.pt").exists(), run
                json_records = [json.loads(line) for line in (run / "metrics.jsonl").open()]
                evals = [record for record in json_records if "episode/eval_score" in record]
                assert len(evals) == 51 and 500000 <= evals[-1]["step"] < 500032
                series, receipt = read_tensorboard(run)
                tb_eval = {step: value for step, value, _ in series["episode/eval_score"]}
                assert all(np.isclose(tb_eval[row["step"]], row["episode/eval_score"], rtol=1e-6, atol=1e-6) for row in evals)
                max_diff = 0.0
                for tag in SCALAR_TAGS:
                    if tag not in series:
                        continue
                    tb_points = {step: value for step, value, _ in series[tag]}
                    for row in json_records:
                        if tag in row and row["step"] in tb_points and isinstance(row[tag], (int, float)):
                            max_diff = max(max_diff, abs(tb_points[row["step"]] - row[tag]))
                stats = series_stats(series)
                steps = np.array([record["step"] for record in evals])
                scores = np.array([record["episode/eval_score"] for record in evals])
                summary = {"label": label, "task": task, "seed": seed, "run": str(run.relative_to(ROOT)),
                           "is_rec": is_rec, "config": config, "tensorboard_receipt": receipt,
                           "tensorboard_json_max_abs_difference": max_diff, "metrics": stats,
                           "final_eval": float(scores[-1]), "best_eval": float(scores.max()),
                           "eval_auc_average": float(np.trapz(scores, steps) / (steps[-1] - steps[0])),
                           "eval_curve": {"steps": steps.tolist(), "scores": scores.tolist()}}
                if is_rec:
                    summary["reconstruction"] = json.loads((run / "reconstruction_summary.json").read_text())
                    summary["guard"] = json.loads((run / "reconstruction_guard.json").read_text())
                    rejections = run / "reconstruction_rejections.jsonl"
                    rejection_stats = {"restore": 0, "rollout": 0, "other": 0, "pair_names": {}}
                    if rejections.exists():
                        for line in rejections.open():
                            event = json.loads(line)
                            phase = event.get("phase", "other")
                            rejection_stats[phase if phase in rejection_stats else "other"] += 1
                            names = str(event.get("geom_names", event.get("geometry_names", "unknown")))
                            rejection_stats["pair_names"][names] = rejection_stats["pair_names"].get(names, 0) + 1
                    summary["rejection_details"] = rejection_stats
                results.append(summary)
                key = f"{label}/{task}/{seed}"
                all_series[key] = series
                for tag, rows in series.items():
                    for step, value, wall in rows:
                        flat.append([label, task, seed, tag, step, value, wall])
                print(f"{label} {task} s{seed}: final={scores[-1]:.3f}; TB scalar records={receipt['scalar_records']}", flush=True)
    (OUT / "evidence.json").write_text(json.dumps({"runs": results}, indent=2) + "\n")
    (OUT / "selected_tensorboard_series.json").write_text(json.dumps(all_series) + "\n")
    with (OUT / "selected_scalars.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "task", "seed", "tag", "env_step", "value", "wall_time"])
        writer.writerows(flat)
    with (OUT / "group_summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "task", "eval_mean", "eval_sample_sd", "eval_auc_mean", "restore_reject_pct",
                         "reconstruction_pct", "physics_loss_late", "effective_horizon_late", "batch_recon_fraction_late"])
        for label, _, _, is_rec in specifications:
            for task in TASKS:
                rows = [row for row in results if row["label"] == label and row["task"] == task]
                def mean_metric(tag):
                    vals = [row["metrics"][tag]["late"]["mean"] for row in rows if tag in row["metrics"] and "late" in row["metrics"][tag]]
                    return float(np.mean(vals)) if vals else None
                restore_reject = recon_fraction = None
                if is_rec:
                    restore_reject = 100 * sum(row["reconstruction"].get("reconstruction/rejected_restores", 0) for row in rows) / sum(row["reconstruction"]["reconstruction/restore_attempts"] for row in rows)
                    recon_fraction = 100 * np.mean([row["reconstruction"]["reconstruction/interaction_fraction"] for row in rows])
                writer.writerow([label, task, np.mean([row["final_eval"] for row in rows]), np.std([row["final_eval"] for row in rows], ddof=1),
                                 np.mean([row["eval_auc_average"] for row in rows]), restore_reject, recon_fraction,
                                 mean_metric("train/loss/physics"), mean_metric("train/dynamic_trunc/effective_horizon"),
                                 mean_metric("train/reconstruction/batch_valid_fraction")])
    print("Completed", len(results), "runs; selected scalar points", len(flat), flush=True)


if __name__ == "__main__":
    main()
