"""Bounded checkpoint workers with independent stage logs and recoverable outputs."""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "logdir/diagnostics/paired_adv_multi_20261124"
QUEUES = {
    "6": [("quadruped_run", 1), ("finger_spin", 1), ("hopper_hop", 42), ("quadruped_run", 100)],
    "7": [("hopper_hop", 1), ("quadruped_run", 42), ("finger_spin", 42), ("hopper_hop", 100), ("finger_spin", 100)],
}


def run(gpu):
    errors = {}
    for stages in (["guard"], ["pool", "pairs"]):
        for task, seed in QUEUES[gpu]:
            case = f"{task}_s{seed}"
            dest = OUT / case
            dest.mkdir(parents=True, exist_ok=True)
            for stage in stages:
                if case in errors or (dest / "outcome.json").is_file():
                    break
                marker = dest / f"{stage}.ok"
                if marker.is_file():
                    continue
                log = dest / f"{stage}.log"
                print(datetime.now(timezone.utc).isoformat(), case, stage, flush=True)
                with log.open("a") as stream:
                    proc = subprocess.run(
                        [sys.executable, "-B", "-u", str(HERE / "run_checkpoint.py"), task, str(seed), stage],
                        cwd=ROOT,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                    )
                if proc.returncode:
                    errors[case] = dict(stage=stage, exit_code=proc.returncode)
                    break
                marker.write_text(datetime.now(timezone.utc).isoformat() + "\n")
    (OUT / f"queue_{gpu}_exit.json").write_text(json.dumps(errors, indent=2) + "\n")
    print("FINISHED", gpu, errors, flush=True)
    return bool(errors)


if __name__ == "__main__":
    sys.exit(run(os.environ["CUDA_VISIBLE_DEVICES"]))
