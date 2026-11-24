"""Compare logged Hopper proprio reward losses, grouping completed runs by last evaluation."""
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
METRIC = "train/loss/rew"
EXAMPLE = "CC_eps0.05_recoff_wasser_symlog_advpositive_only_f64_H15"


def load_runs():
    runs = []
    for path in sorted(Path("logdir").rglob(".hydra/config.yaml")):
        cfg = yaml.load(path.read_bytes(), Loader=yaml.CSafeLoader)
        env = cfg["env"]
        if env["task"] != "dmc_hopper_hop" or env["encoder"]["cnn_keys"] != "$^" or int(env["steps"]) != 510000:
            continue
        run = path.parent.parent
        log = run / "metrics.jsonl"
        if not log.exists():
            continue
        rows = [json.loads(line) for line in log.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")]
        evals = [(r["step"], r["episode/eval_score"]) for r in rows if "episode/eval_score" in r]
        trainer = cfg["trainer"]
        grace = 0 if trainer.get("eval_at_last", False) else int(trainer["eval_every"])
        complete = bool(evals and evals[-1][0] >= 510000 - grace and (run/"latest.pt").is_file())
        loss = [(r["step"],r[METRIC]) for r in rows if METRIC in r]
        if not loss:
            continue
        if not complete and run.parent.name != EXAMPLE:
            continue
        assert all(s1<s2 for (s1,_),(s2,_) in zip(loss,loss[1:]))
        assert all(s1<s2 for (s1,_),(s2,_) in zip(evals,evals[1:]))
        data = np.asarray(loss)
        assert np.isfinite(data).all() and (data[:,1]>=0).all()
        runs.append(dict(path=run,seed=int(cfg["seed"]),final=evals[-1][1] if complete else None,
                         steps=data[:,0].astype(int),loss=data[:,1]))
    return runs


def windows(runs, width):
    # Combine the final 10k steps with the preceding full window (510k budget).
    edges = list(range(0,500000,width)) + [510000]
    out = []
    for run in runs:
        for lo,hi in zip(edges,edges[1:]):
            mask = (run["steps"]>=lo) & (run["steps"]<hi if hi!=510000 else run["steps"]<=hi)
            if not mask.any():
                continue
            steps = run["steps"][mask]
            out.append(dict(run=str(run["path"]), seed=run["seed"], final_eval=run["final"],
                            nominal_window=width,start=lo,end=hi,n_logged=int(mask.sum()),
                            first_step=int(steps[0]),last_step=int(steps[-1]),
                            mean_step=float(steps.mean()),mean_loss=float(run["loss"][mask].mean())))
    return out


def main():
    runs = load_runs()
    fine,coarse = windows(runs,25000),windows(runs,100000)
    with (OUT/"reward_loss_time_windows.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(fine[0]))
        writer.writeheader()
        writer.writerows(fine+coarse)
    finished = [r for r in runs if r["final"] is not None]
    print("Completed:",len(finished),"logged update counts:",Counter(len(r["loss"]) for r in finished))
    fig,(left,right) = plt.subplots(1,2,figsize=(11.6,4.6),layout="constrained")
    colors = ["#ad4133","#17696c"]
    for i,(label,qualifies) in enumerate([("Final eval <1",lambda v:v<1),("Final eval ≥1",lambda v:v>=1)]):
        total = sum(qualifies(r["final"]) for r in finished)
        groups = defaultdict(list)
        for w in fine:
            if w["final_eval"] is not None and qualifies(w["final_eval"]):
                groups[w["start"]].append(w)
        x,quantiles = [],[]
        for start in sorted(groups):
            group = groups[start]
            assert len(group)==total
            x.append(np.median([r["mean_step"] for r in group])/1000)
            quantiles.append(np.percentile([r["mean_loss"] for r in group],[25,50,75]))
        low,mid,high = np.array(quantiles).T
        left.fill_between(x,low,high,color=colors[i],alpha=.14,linewidth=0)
        left.plot(x,mid,lw=2.6,color=colors[i],label=f"{label}  (n={total})")
    left.set_title("Completed runs · median and middle 50%")
    for seed,color in ((1,colors[0]),(42,colors[1]),(100,"#675485")):
        chosen = [r for r in runs if r["path"].parent.name==EXAMPLE and r["seed"]==seed]
        assert len(chosen)==1
        run = chosen[0]
        sample = sorted((w for w in fine if w["run"]==str(run["path"])),key=lambda w:w["start"])
        end = "awaiting final eval" if run["final"] is None else f"final eval {run['final']:.3g}"
        right.plot([w["mean_step"]/1000 for w in sample],[w["mean_loss"] for w in sample],
                   ls="--" if run["final"] is None else "-",marker=".",lw=2,color=color,label=f"Seed {seed} · {end}")
        print(seed,"last recorded",run["steps"][-1],"last loss",run["loss"][-1],"eval",run["final"])
    right.set_title("CC · positive_only · ε=0.05 · H=15")
    for ax in (left,right):
        ax.set(xlabel="Environment steps (thousands)",yscale="log",xlim=(0,510))
        ax.grid(axis="y",which="major",alpha=.22)
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(frameon=False,fontsize=9,loc="upper left")
    limits = [ax.get_ylim() for ax in (left,right)]
    for ax in (left,right):
        ax.set_ylim(min(v[0] for v in limits),max(v[1] for v in limits)*1.8)
    left.set_ylabel("Logged reward-head cross-entropy (nats)")
    fig.savefig(OUT/"reward_loss_learning_curves.png",dpi=175)
    for start in range(0,500000,100000):
        subset = [r for r in coarse if r["start"]==start and r["final_eval"] is not None]
        print(start,[(name,len(vals),float(np.median(vals))) for name,fn in
                     [("low",lambda x:x<1),("other",lambda x:x>=1),("middle",lambda x:1<=x<50),("high",lambda x:x>=50)]
                     for vals in [[r["mean_loss"] for r in subset if fn(r["final_eval"])]]])


if __name__ == "__main__":
    main()
