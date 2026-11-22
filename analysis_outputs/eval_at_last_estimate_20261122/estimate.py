"""Estimate periodic evaluation overhead from neighboring logged intervals."""

import json
from pathlib import Path
import struct

import numpy as np
from tensorboard.compat.proto import event_pb2

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def scalar_times(run):
    values = {"fps/fps": {}, "episode/eval_score": {}}
    for path in sorted(run.glob("events.out.tfevents.*")):
        with path.open("rb") as handle:
            while header := handle.read(8):
                assert len(header) == 8
                length = struct.unpack("<Q", header)[0]
                handle.read(4)
                if length > 256 * 1024:
                    handle.seek(length + 4, 1)
                    continue
                payload = handle.read(length)
                assert len(payload) == length and len(handle.read(4)) == 4
                event = event_pb2.Event.FromString(payload)
                for value in event.summary.value:
                    if value.tag in values and value.HasField("simple_value"):
                        values[value.tag][int(event.step)] = float(event.wall_time)
    return values


def main():
    results = []
    for path in sorted((ROOT / "logdir/VE_wasser_H15").glob("*_vision_s*/metrics.jsonl")):
        records = [json.loads(line) for line in path.open()]
        frames = [row for row in records if "fps/fps" in row]
        eval_steps = np.asarray([row["step"] for row in records if "episode/eval_score" in row])
        assert len(eval_steps) == 101
        tb = scalar_times(path.parent)
        segments = []
        differences = []
        for previous, current in zip(frames, frames[1:]):
            delta = current["step"] - previous["step"]
            fps = current["fps/fps"]
            if fps <= 0 or delta <= 0:
                continue
            elapsed = delta / fps
            wall_elapsed = tb["fps/fps"][current["step"]] - tb["fps/fps"][previous["step"]]
            differences.append(abs(elapsed - wall_elapsed))
            count = int(((eval_steps > previous["step"]) & (eval_steps <= current["step"])).sum())
            segments.append({"start": previous["step"], "end": current["step"], "steps": delta,
                             "elapsed_json_fps": elapsed, "elapsed_tb": wall_elapsed, "evaluations": count})
        clean = [row for row in segments if row["evaluations"] == 0 and row["start"] >= 20000]
        affected = [row for row in segments if row["evaluations"] > 0 and row["start"] >= 20000]
        centers = np.asarray([(row["start"] + row["end"]) / 2 for row in clean])
        rates = np.asarray([row["elapsed_tb"] / row["steps"] for row in clean])
        estimates = []
        for row in affected:
            training = np.interp((row["start"] + row["end"]) / 2, centers, rates) * row["steps"]
            estimates.append((row["elapsed_tb"] - training) / row["evaluations"])
        # Do not clip negative residuals; clipping would bias the overhead upward.
        mean = float(np.mean(estimates))
        events = list(path.parent.glob("events.out.tfevents.*"))
        assert len(events) == 1
        total = (path.parent / "latest.pt").stat().st_mtime - int(events[0].name.split(".")[3])
        task = path.parent.name.split("_vision_")[0].removeprefix("dmc_")
        results.append({"run": str(path.parent.relative_to(ROOT)), "task": task, "intervals": len(estimates),
                        "mean_eval_seconds_estimate": mean, "median_eval_seconds_estimate": float(np.median(estimates)),
                        "negative_residual_count": int(sum(value < 0 for value in estimates)),
                        "saved_100_evaluations_minutes_estimate": 100 * mean / 60,
                        "direct_saved_fraction_of_old_total_pct_estimate": 100 * 100 * mean / total,
                        "median_abs_json_fps_vs_tb_duration_difference_seconds": float(np.median(differences)),
                        "per_eval_residuals_seconds": estimates})
    summary = {"method": "Interpolated training-only rate from adjacent non-evaluation FPS intervals; subtract from evaluation-containing intervals. Excludes first 20k, keeps signed residuals.",
               "limitations": ["Observational estimate, not instrumented eval start/end timing", "Concurrent jobs and logging can affect residuals", "Current batch is three jobs/GPU; old vision batch was up to four", "Final-only evaluation separately creates workers, adding an unmeasured one-time startup cost", "No matched controlled total-runtime measurement"],
               "runs": results, "tasks": {}}
    for task in ["finger_spin", "hopper_hop", "quadruped_run", "walker_walk"]:
        rows = [row for row in results if row["task"] == task]
        summary["tasks"][task] = {
            "mean_saved_minutes_estimate": float(np.mean([row["saved_100_evaluations_minutes_estimate"] for row in rows])),
            "mean_eval_seconds_estimate": float(np.mean([row["mean_eval_seconds_estimate"] for row in rows])),
            "mean_old_runtime_fraction_pct_estimate": float(np.mean([row["direct_saved_fraction_of_old_total_pct_estimate"] for row in rows])),
        }
    (OUT / "estimates.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["tasks"], indent=2))
    print("Median absolute JSON-FPS/TensorBoard interval timing discrepancy:", np.median([row["median_abs_json_fps_vs_tb_duration_difference_seconds"] for row in results]))


if __name__ == "__main__":
    main()
