"""Read completed campaign logs; no model execution or training mutation."""

import csv
import hashlib
import json
import statistics
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
METHODS = ["CC_recon_wasser_symlog_advoff_f64_H15", "CC_recon_wasser_symlog_advpositive_only_f64_H15",
           "CQ_wasser_symlog_advoff_f64_H15", "CQ_wasser_symlog_advpositive_only_f64_H15"]


def main():
    results = []
    for method in METHODS:
        for task in ["finger_spin", "hopper_hop", "quadruped_run"]:
            for seed in [1, 42, 100]:
                run = ROOT / "logdir" / method / f"dmc_{task}_proprio_s{seed}_1120"
                config = yaml.safe_load((run / ".hydra/config.yaml").read_text())
                assert config["reconstruction"]["enabled"]
                records = [json.loads(line) for line in (run / "metrics.jsonl").open()]
                train = [row for row in records if "fps/fps" in row]
                final = json.loads((run / "reconstruction_summary.json").read_text())
                events = list(run.glob("events.out.tfevents.*"))
                start = min(int(event.name.split(".")[3]) for event in events)
                end = (run / "latest.pt").stat().st_mtime
                phases = {}
                for label, lower, upper in [("before_branches", 20000, 90000), ("after_branches", 150000, 500000)]:
                    rows = [row for row in train if lower <= row["step"] < upper]
                    fps = [row["fps/fps"] for row in rows]
                    phases[label] = {"median_fps": statistics.median(fps), "min_fps": min(fps),
                                     "max_fps": max(fps), "logged_intervals": len(rows)}
                updates = max(row["train/opt/updates"] for row in train)
                refresh = config["reconstruction"]["candidates"]["refresh_every_updates"]
                capacity = config["reconstruction"]["candidates"]["capacity"]
                feature_dim = config["model"]["deter"] + config["model"]["rssm"]["stoch"] * config["model"]["discrete"]
                item = {
                    "run": str(run.relative_to(ROOT)), "method": method, "task": task, "seed": seed,
                    "start_epoch_estimate": start, "end_epoch": end, "wall_hours_estimate": (end - start) / 3600,
                    "phase_fps": phases, "logged_updates": updates,
                    "last_deferred_updates": train[-1].get("train/opt/deferred_updates"),
                    "candidate_capacity": capacity, "candidate_refresh_updates": refresh, "feature_dim": feature_dim,
                    "candidate_packet_count_estimate": int(updates // refresh + 1),
                    "feature_packet_mib_float32_estimate": capacity * feature_dim * 4 / 2**20,
                    "final_reconstruction": final,
                    "event_file_count": len(events),
                }
                results.append(item)
    hashes = {str(path): hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
              for path in [Path("buffer.py"), Path("dreamer.py"), Path("rssm.py"),
                           Path("reconstruction/controller.py"), Path("reconstruction/decoder.py")]}
    (OUT / "log_evidence.json").write_text(json.dumps({"source_sha256": hashes, "runs": results}, indent=2) + "\n")
    with (OUT / "run_summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "task", "seed", "hours", "before_fps_median", "after_fps_median", "updates",
                         "inserted_candidates", "expired_candidates", "committed_branches", "reconstruction_fraction"])
        for row in results:
            final = row["final_reconstruction"]
            writer.writerow([row["method"], row["task"], row["seed"], row["wall_hours_estimate"],
                             row["phase_fps"]["before_branches"]["median_fps"],
                             row["phase_fps"]["after_branches"]["median_fps"], row["logged_updates"],
                             final["reconstruction/candidate/inserted"], final["reconstruction/candidate/expired"],
                             final["reconstruction/committed_branches"], final["reconstruction/interaction_fraction"]])
    for method in METHODS:
        rows = [row for row in results if row["method"] == method and row["task"] == "finger_spin"]
        print(method, "hours", [round(row["wall_hours_estimate"], 2) for row in rows],
              "before_fps", [round(row["phase_fps"]["before_branches"]["median_fps"], 2) for row in rows],
              "after_fps", [round(row["phase_fps"]["after_branches"]["median_fps"], 2) for row in rows])
    print("Validated runs:", len(results))


if __name__ == "__main__":
    main()
