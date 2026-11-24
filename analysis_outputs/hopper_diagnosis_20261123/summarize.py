"""Scan saved Hydra runs. Run from repo root. CSVs preserve the snapshot used for reporting."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

import yaml

OUT = Path(__file__).resolve().parent
ROOT = Path("logdir")
KEYS = {
    "score": "episode/score", "entropy": "train/action_entropy", "reward": "train/rew",
    "value": "train/val", "ens_std": "train/value_ensemble_std", "horizon": "train/dynamic_trunc/effective_horizon",
    "bypass": "train/dynamic_trunc/bypass_rate", "reward_loss": "train/loss/rew",
    "policy_loss": "train/loss/policy", "value_loss": "train/loss/value", "adv_std": "train/adv_std",
    "action_std": "train/action_std", "grad_scale": "train/opt/grad_scale",
}


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    runs, curves, windows = [], [], []
    for path in sorted(ROOT.rglob(".hydra/config.yaml")):
        run = path.parent.parent
        config = yaml.load(path.read_bytes(), Loader=yaml.CSafeLoader)
        env, model = config["env"], config["model"]
        metrics = run / "metrics.jsonl"
        rows = []
        if metrics.exists():
            for line in metrics.read_bytes().splitlines(keepends=True):
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    if line.endswith(b"\n"):
                        raise
        evals = [(r["step"],r["episode/eval_score"]) for r in rows if "episode/eval_score" in r]
        episodes = [(r["step"],r["episode/score"]) for r in rows if "episode/score" in r]
        assert all(math.isfinite(v) for _,v in evals + episodes)
        resets = sum(a[0] >= b[0] for a,b in zip(evals,evals[1:]))
        budget = int(env["steps"])
        eval_last = bool(config["trainer"].get("eval_at_last",False))
        checkpoint = (run / "latest.pt").is_file()
        s, v = evals[-1] if evals else (None,None)
        interval = int(config["trainer"]["eval_every"])
        terminal = bool(evals and checkpoint and s >= budget - (0 if eval_last else interval) and not resets)
        tr = model.get("dynamic_trunc",{})
        curves.extend(dict(run=str(run),step=k,eval_score=x) for k,x in evals)
        signature = hashlib.sha256(repr((evals,episodes)).encode()).hexdigest() if evals else ""
        runs.append(dict(run=str(run),method=str(run.parent.relative_to(ROOT)),task=env["task"],
                         obs="proprio" if env["encoder"]["cnn_keys"]=="$^" else "vision",
                         seed=config["seed"],budget=budget,repeat=env["action_repeat"],ratio=env["train_ratio"],
                         rep=model["rep_loss"],ensemble=model.get("value_ensemble_type","categorical"),
                         heads=model.get("value_ensemble_size"),H=model["imag_horizon"],trunc=tr.get("enabled"),
                         warmup=tr.get("warmup_steps"),adv=tr.get("advantage",{}).get("mode","off"),
                         eps=tr.get("bypass_prob",0),rec=config.get("reconstruction",{}).get("enabled",False),
                         final_only=eval_last,n_config_eval=env["eval_episode_num"],checkpoint=checkpoint,
                         max_logged_step=max((r["step"] for r in rows),default=None),n_eval=len(evals),
                         last_eval_step=s,last_eval=v,peak_eval=max((x for _,x in evals),default=None),
                         last5=mean([x for _,x in evals[-5:]]) if evals else None,eligible=terminal,
                         eval_step_resets=resets,history_hash=signature))
        if env["task"]!="dmc_hopper_hop":
            continue
        for lo,hi in [(0,100000),(100000,200000),(200000,300000),(300000,400000),(400000,510001)]:
            block=[r for r in rows if lo<=r["step"]<hi]
            w=dict(run=str(run),lo=lo,hi=hi)
            for label,key in KEYS.items():
                vals=[r[key] for r in block if key in r]
                w[label]=mean(vals) if vals else None
                if label=="score":
                    w["episode_count"]=len(vals)
                    w["median_score"]=median(vals) if vals else None
                    w["episode_ge10"]=mean(v>=10 for v in vals) if vals else None
                    w["episode_ge50"]=mean(v>=50 for v in vals) if vals else None
                    w["max_episode"]=max(vals,default=None)
            windows.append(w)
    write("runs.csv",runs)
    write("eval_history.csv",curves)
    write("hopper_training_windows.csv",windows)


if __name__=="__main__":
    main()
