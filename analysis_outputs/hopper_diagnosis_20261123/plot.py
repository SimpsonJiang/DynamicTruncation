"""Render the diagnostic figure from the saved analysis tables."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent


def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def main():
    runs={r["run"]:r for r in read("runs.csv") if r["obs"]=="proprio" and r["task"]=="dmc_hopper_hop"
          and r["eligible"]=="True"}
    hist=defaultdict(list)
    for row in read("eval_history.csv"):
        if row["run"] in runs and runs[row["run"]]["n_eval"]=="51":
            hist[row["run"]].append(float(row["eval_score"]))
    episodes=defaultdict(list)
    for row in read("checkpoint_episodes.csv"):
        episodes[row["run"],row["action"]].append(float(row["stand"])*100)
    assert len(episodes)==12 and all(len(v)==10 for v in episodes.values())
    fig,(a,b)=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    for lo,hi,color,title in [(0,1,"#A23C2D","<1"),(1,50,"#6A7281","1 to <50"),(50,np.inf,"#166A6A","≥50")]:
        curves=[v for run,v in hist.items() if lo<=float(runs[run]["last_eval"])<hi]
        p25,mid,p75=np.percentile(curves,[25,50,75],axis=0)
        x=np.arange(len(mid))*10
        a.fill_between(x,p25,p75,color=color,alpha=.15)
        a.plot(x,mid,color=color,lw=2,label=f"Final {title} (n={len(curves)})")
    a.set(xlabel="Environment steps (thousands)",ylabel="Evaluation return",
          title="Hopper proprio · periodic evaluations",yscale="symlog")
    a.set_yticks([0,1,10,100,200],labels=["0","1","10","100","200"])
    a.legend(frameon=False,fontsize=9)
    keys=sorted({k[0] for k in episodes},key=lambda k:float(runs[k]["last_eval"]))
    y=np.arange(len(keys))
    for action,offset,color in [("mode",-.17,"#166A6A"),("sample",.17,"#996420")]:
        vals=[np.mean(episodes[k,action]) for k in keys]
        b.barh(y+offset,vals,.3,color=color,label=action.capitalize())
        for i,v in enumerate(vals):
            b.text(v+.35,i+offset,f"{v:.2f}%",va="center",fontsize=7)
    labels=[f"{'CC' if runs[k]['ensemble']=='categorical' else 'CQ'}  {runs[k]['adv']}  s{runs[k]['seed']}" for k in keys]
    b.set_yticks(y,labels=labels,fontsize=8)
    b.invert_yaxis()
    b.set(xlabel="Time inside standing height range (%)",title="Frozen policies · same 10 initial states")
    b.margins(x=.17)
    b.legend(frameon=False,fontsize=9)
    for ax in (a,b):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(color="#bbb",alpha=.25)
        ax.set_axisbelow(True)
    fig.savefig(OUT/"hopper_diagnosis.png",dpi=165)


if __name__=="__main__":
    main()
