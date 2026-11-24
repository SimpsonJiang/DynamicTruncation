"""Plot the saved reward-loss snapshot. Run after reward_loss.py."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent


def read(name):
    with (OUT / name).open() as stream:
        return list(csv.DictReader(stream))


def main():
    windows=read("reward_loss_windows.csv")
    breakdown=read("reward_loss_breakdown.csv")
    fig,(left,right)=plt.subplots(1,2,figsize=(11,4.3),layout="constrained")
    colors={1:"#AF4838",42:"#147571",100:"#686580"}
    for seed in colors:
        selected=[w for w in windows if "/CC_eps" in w["run"] and "advpositive_only" in w["run"]
                  and f"_s{seed}_1122" in w["run"]]
        path=Path(selected[0]["run"])/"metrics.jsonl"
        cutoff=max(int(w["last_logged_loss_step"]) for w in selected)
        with path.open() as stream:
            data=[(r["step"]/1000,r["train/loss/rew"]) for line in stream
                  if line.endswith("\n") and (r:=json.loads(line))["step"]<=cutoff and "train/loss/rew" in r]
        x,y=np.asarray(data).T
        left.plot(x[4:],np.convolve(y,np.ones(5)/5,mode="valid"),label=f"Seed {seed}",color=colors[seed],lw=2)
    left.set(xlabel="Environment steps (thousands)",ylabel="Replay reward loss (nats, log scale)",
             title="CC positive_only · five logged batches per point",yscale="log")
    left.legend(frameon=False)
    xs=np.arange(2)
    models=["positive_only_s1","off_s42","positive_only_s42"]
    labels=["Failed seed 1","Failed seed 42","Successful seed 42"]
    for j,(model,label,color) in enumerate(zip(models,labels,["#AF4838","#B47A20","#147571"])):
        vals=[float(next(r for r in breakdown if r["source"]=="positive_only_s42" and r["model"]==model
                         and r["actions"]=="mode" and r["group"]==g)["ce"]) for g in ("zero","positive_ge_0.1")]
        right.scatter(xs+(j-1)*.10,vals,label=label,color=color,s=52)
    right.set(xticks=xs,xticklabels=["Reward = 0","Reward ≥ 0.1"],xlim=(-.48,1.48),yscale="log",
              ylabel="Conditional reward loss (nats, log scale)",title="Fixed observations and actions · same targets")
    right.legend(frameon=False,fontsize=8,loc="center left")
    for ax in (left,right):
        ax.grid(axis="y",alpha=.25)
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT / "reward_loss.png",dpi=165)


if __name__=="__main__":
    main()
