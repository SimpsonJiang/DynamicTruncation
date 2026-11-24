"""Reproduce the three-task reward-loss comparison from logdir, from the repository root."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

OUT = Path(__file__).resolve().parent
TASKS = {"dmc_finger_spin": "Finger spin", "dmc_quadruped_run": "Quadruped run", "dmc_hopper_hop": "Hopper hop"}
COLORS = {"dmc_finger_spin": "#00796c", "dmc_quadruped_run": "#3057a6", "dmc_hopper_hop": "#b24932"}
LOSS = "train/loss/rew"


def load():
    runs = []
    for path in sorted(Path("logdir").rglob(".hydra/config.yaml")):
        cfg = yaml.load(path.read_bytes(), Loader=yaml.CSafeLoader)
        env = cfg["env"]
        task = env["task"]
        obs = "proprio" if env["encoder"]["cnn_keys"] == "$^" else "vision"
        budget = int(env["steps"])
        run = path.parent.parent
        if task not in TASKS or budget != {"proprio": 510000, "vision": 1010000}[obs]:
            continue
        if not (run / "latest.pt").is_file() or not (run / "metrics.jsonl").is_file():
            continue
        loss, evaluations, episodes = [], [], []
        for line in (run / "metrics.jsonl").read_bytes().splitlines(keepends=True):
            if not line.endswith(b"\n"):
                continue
            row = json.loads(line)
            for key, seq in [(LOSS, loss), ("episode/eval_score", evaluations), ("episode/score", episodes)]:
                if key in row:
                    seq.append((row["step"], row[key]))
        grace = 0 if cfg["trainer"].get("eval_at_last", False) else int(cfg["trainer"]["eval_every"])
        if not evaluations or evaluations[-1][0] < budget-grace:
            continue
        for seq in (loss, evaluations):
            assert seq and all(a[0]<b[0] for a,b in zip(seq,seq[1:])) and np.isfinite(seq).all(), run
        assert env["action_repeat"]==2 and cfg["model"]["reward"]["dist"]["name"]=="symexp_twohot"
        model = cfg["model"]
        assert model["reward"]["dist"]["bin_num"]==255
        comparable = (str(run.parent), run.name.split("_")[-1], cfg["seed"], env["action_repeat"],
                      env["env_num"], env["train_ratio"], cfg["batch_size"], cfg["batch_length"],
                      model["rep_loss"], model["imag_horizon"], model.get("value_ensemble_type"),
                      model.get("uncer_metric"), model.get("distance_space"),
                      repr(model.get("dynamic_trunc")), cfg.get("reconstruction",{}).get("enabled",False))
        runs.append(dict(run=str(run), task=task, obs=obs, budget=budget, seed=cfg["seed"],
                         pair=comparable, eval=evaluations[-1][1], loss=np.asarray(loss),
                         episodes=np.asarray(episodes)))
    for obs in ("proprio","vision"):
        members=defaultdict(list)
        for run in runs:
            if run["obs"]==obs:
                members[run["pair"]].append(run["task"])
        for tasks in members.values():
            assert len(tasks)==len(set(tasks))
        for run in runs:
            if run["obs"]==obs:
                run["matched"] = set(members[run["pair"]])==set(TASKS)
    return runs


def window_rows(runs):
    rows = []
    for run in runs:
        steps,loss = run["loss"].T
        e_steps,e_score = run["episodes"].T
        for width in (25000,100000):
            edges = list(range(0,run["budget"]-10000,width)) + [run["budget"]]
            for lo,hi in zip(edges,edges[1:]):
                end = hi+int(hi==run["budget"])
                keep = (lo<=steps)&(steps<end)
                rewards = e_score[(lo<=e_steps)&(e_steps<end)]
                assert keep.any()
                rows.append(dict(run=run["run"],task=run["task"],obs=run["obs"],seed=run["seed"],
                                 final_eval=run["eval"],matched=run["matched"],width=width,start=lo,end=hi,
                                 mean_step=steps[keep].mean(),logged_batches=int(keep.sum()),
                                 reward_loss=loss[keep].mean(),logged_episodes=len(rewards),
                                 episode_score=rewards.mean() if len(rewards) else None))
    return rows


def main():
    runs = load()
    rows = window_rows(runs)
    with (OUT/"task_reward_loss_windows.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1,2,figsize=(12,4.5),layout="constrained",sharey=True)
    for ax,obs in zip(axes,("proprio","vision")):
        budget = 510 if obs=="proprio" else 1010
        for task,title in TASKS.items():
            pool = [r for r in runs if r["task"]==task and r["obs"]==obs]
            print(obs,task,"n",len(pool),"matched",sum(r["matched"] for r in pool),
                  "near zero",sum(r["eval"]<1 for r in pool),"range eval", min(r["eval"] for r in pool),
                  max(r["eval"] for r in pool),"logging counts",dict(Counter(len(r["loss"]) for r in pool)))
            grouped = defaultdict(list)
            for r in rows:
                if r["obs"]==obs and r["task"]==task and r["width"]==25000:
                    grouped[r["start"]].append(r)
            steps, bands = [], []
            for start in sorted(grouped):
                g = grouped[start]
                assert len(g)==len(pool)
                steps.append(np.median([r["mean_step"] for r in g])/1000)
                bands.append(np.percentile([r["reward_loss"] for r in g],[25,50,75]))
            lower,center,upper = np.array(bands).T
            ax.fill_between(steps,lower,upper,color=COLORS[task],alpha=.15,linewidth=0)
            ax.plot(steps,center,color=COLORS[task],lw=2.3,label=f"{title}  (n={len(pool)})")
        ax.set(title=f"{'Proprio' if obs=='proprio' else 'Vision'} · {budget:,}k environment steps",
               xlabel="Environment steps (thousands)",yscale="log",xlim=(0,budget))
        ax.grid(axis="y",alpha=.22)
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(frameon=False,loc="lower right",fontsize=9)
    axes[0].set_ylabel("Reward-head cross-entropy (nats)")
    fig.savefig(OUT/"task_reward_loss_curves.png",dpi=170)


if __name__=="__main__":
    main()
